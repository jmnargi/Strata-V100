// src/muse/strata_muse_launch.cpp - exec the sibling strata-muse binary for muse-glimmer GGUFs.
#include "strata/muse/launch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace strata::muse {

int run(int argc, char ** argv) {
    std::filesystem::path exe;
#ifdef _WIN32
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) exe = std::filesystem::path(buf);
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        exe = std::filesystem::path(buf);
    }
#endif
    std::filesystem::path target = "strata-muse";
    if (!exe.empty()) {
        auto sibling = exe.parent_path() / "strata-muse";
#ifdef _WIN32
        sibling += ".exe";
#endif
        if (std::filesystem::exists(sibling)) target = sibling;
    }

    std::vector<char *> args;
    args.reserve(argc + 1);
    args.push_back(const_cast<char *>(target.string().c_str()));
    for (int i = 1; i < argc; ++i) args.push_back(argv[i]);
    args.push_back(nullptr);

#ifdef _WIN32
    const intptr_t rc = _execv(target.string().c_str(), args.data());
#else
    const int rc = execv(target.string().c_str(), args.data());
#endif
    std::fprintf(stderr, "strata: could not launch %s (build with -DSTRATA_MUSE_GLIMMER=ON)\n",
            target.string().c_str());
    return rc == -1 ? 1 : (int) rc;
}

} // namespace strata::muse
