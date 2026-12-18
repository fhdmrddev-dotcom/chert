// Settings from the environment: CHERT_<name>, or E2080_<name> (Chert's former name, still read).
#pragma once
#include <cstdlib>
#include <string>

inline const char * chert_env(const char * name) {
    const char * v = std::getenv((std::string("CHERT_") + name).c_str());
    return v ? v : std::getenv((std::string("E2080_") + name).c_str());
}
