#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#define EV_ASSERT_TRUE(cond)                                                       \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                  \
                      << " expected true: " << #cond << "\n";                      \
            std::abort();                                                          \
        }                                                                          \
    } while (false)

#define EV_ASSERT_EQ(a, b)                                                         \
    do {                                                                           \
        const auto _va = (a);                                                      \
        const auto _vb = (b);                                                      \
        if (!(_va == _vb)) {                                                       \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                  \
                      << " expected " << #a << " == " << #b << "\n";               \
            std::abort();                                                          \
        }                                                                          \
    } while (false)

#define EV_ASSERT_NEAR(a, b, eps)                                                  \
    do {                                                                           \
        const double _va = static_cast<double>(a);                                 \
        const double _vb = static_cast<double>(b);                                 \
        if (std::fabs(_va - _vb) > static_cast<double>(eps)) {                     \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                  \
                      << " expected |" << _va << " - " << _vb << "| <= "           \
                      << (eps) << "\n";                                            \
            std::abort();                                                          \
        }                                                                          \
    } while (false)
