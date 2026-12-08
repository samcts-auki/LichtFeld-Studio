/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/native_fs.hpp"
#include "io/atomic_output_path.hpp"

#include <cerrno>
#include <filesystem>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lfs::preprocessing::detail {
    namespace fs = std::filesystem;

    inline void validate_disparity_relative(const fs::path& path) {
        if (path.empty() || path.has_root_path() || !path.has_filename())
            throw std::runtime_error("Disparity output must be dataset-relative");
        for (const auto& part : path) {
            if (part == ".." || part == "." || part.native().find(fs::path::value_type{}) != part.native().npos)
                throw std::runtime_error("Invalid disparity output component");
#ifdef _WIN32
            if (part.native().find(L':') != part.native().npos)
                throw std::runtime_error("Invalid disparity output component");
#endif
        }
    }

    // Inspect without creating anything during planning. Repeat at publication: preflight
    // is not authority to follow a link, nor to open an existing inode for writing.
    inline bool disparity_exists(const fs::path& root, const fs::path& relative) {
        validate_disparity_relative(relative);
        auto cursor = root;
        for (auto it = relative.begin(); it != relative.end(); ++it) {
            cursor /= *it;
            const auto native = core::native_fs::native_path(cursor, true);
#ifdef _WIN32
            const auto attr = GetFileAttributesW(native.c_str());
            if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_REPARSE_POINT))
                throw std::runtime_error("Linked disparity output: " + cursor.string());
#endif
            const auto status = fs::symlink_status(native);
            if (!fs::exists(status)) return false;
            if (std::next(it) == relative.end() ? !fs::is_regular_file(status) : !fs::is_directory(status))
                throw std::runtime_error("Unsafe disparity output: " + cursor.string());
        }
        return true;
    }

#ifndef _WIN32
    struct DisparityFd {
        int fd;
        explicit DisparityFd(int value) : fd(value) {
            if (fd < 0) throw std::system_error(errno, std::generic_category(), "Open disparity output");
        }
        DisparityFd(const DisparityFd&) = delete;
        ~DisparityFd() { ::close(fd); }
    };
#endif

    template <typename Encode>
    void publish_disparity(const fs::path& root, const fs::path& relative, bool overwrite, Encode encode) {
        const bool existing = disparity_exists(root, relative);
        if (existing && !overwrite)
            throw std::runtime_error("Disparity output already exists: " + relative.string());
        const auto leaf = relative.filename();
        const auto temp = io::make_atomic_temp_output_path(leaf);
#ifdef _WIN32
        // Hold every parent without write/delete sharing so no component can be
        // renamed or changed into a junction between validation and publication.
        using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;
        std::vector<Handle> parents;
        auto parent = core::native_fs::native_path(root, true);
        const auto pin = [&] {
            HANDLE h = CreateFileW(parent.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open disparity directory");
            parents.emplace_back(h, CloseHandle);
            BY_HANDLE_FILE_INFORMATION info{};
            if (!GetFileInformationByHandle(h, &info) || !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
                (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                throw std::runtime_error("Unsafe disparity directory");
        };
        pin();
        for (const auto& part : relative.parent_path()) {
            parent /= part;
            if (!CreateDirectoryW(parent.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
                throw std::runtime_error("Cannot create disparity directory");
            pin();
        }
        const auto scratch = parent / temp;
        const auto dest = parent / leaf;
        HANDLE h = CreateFileW(scratch.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot create temporary disparity file");
        Handle held(h, CloseHandle);
        try {
            encode(scratch);
            held.reset();
            if (!MoveFileExW(scratch.c_str(), dest.c_str(), overwrite ? MOVEFILE_REPLACE_EXISTING : 0))
                throw std::runtime_error("Cannot publish disparity file");
        } catch (...) {
            held.reset();
            DeleteFileW(scratch.c_str());
            throw;
        }
#else
        constexpr int dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
        DisparityFd parent(::open(root.c_str(), dir_flags));
        for (const auto& part : relative.parent_path()) {
            if (::mkdirat(parent.fd, part.c_str(), 0777) != 0 && errno != EEXIST)
                throw std::system_error(errno, std::generic_category(), "Create disparity directory");
            DisparityFd child(::openat(parent.fd, part.c_str(), dir_flags));
            std::swap(parent.fd, child.fd);
        }
        DisparityFd file(::openat(parent.fd, temp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0666));
        try {
            // The path-based PNG encoder must open our new file, never a dataset-supplied name.
            encode(fs::path("/dev/fd") / std::to_string(file.fd));
            if (overwrite) {
                if (::renameat(parent.fd, temp.c_str(), parent.fd, leaf.c_str()) != 0)
                    throw std::system_error(errno, std::generic_category(), "Replace disparity output");
            } else {
                if (::linkat(parent.fd, temp.c_str(), parent.fd, leaf.c_str(), 0) != 0)
                    throw std::system_error(errno, std::generic_category(), "Publish disparity output");
                if (::unlinkat(parent.fd, temp.c_str(), 0) != 0)
                    throw std::system_error(errno, std::generic_category(), "Remove temporary disparity file");
            }
        } catch (...) {
            ::unlinkat(parent.fd, temp.c_str(), 0);
            throw;
        }
#endif
    }
} // namespace lfs::preprocessing::detail
