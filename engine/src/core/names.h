// names.h — the engine's names (plus.toml at the repo root) as the build passes them (engine/tests/ext.py,
// engine/CMakeLists.txt): PLUS_NS = the C++ namespace (plus.toml short), PLUS_ENVP = the environment prefix (env);
// PLUS_ENV("KEY") is the string literal "<env>_KEY". patches.def's <env>_PATCH(…) entries reach patches.h as
// PLUS_PATCH(…) (-D<env>_PATCH=PLUS_PATCH). Comments write the prefix as XX_ (XX_PATCHES = <env>_PATCHES).
#pragma once

#if !defined(PLUS_NS) || !defined(PLUS_ENVP)
#error "PLUS_NS / PLUS_ENVP not defined: build through engine/tests/ext.py or engine/CMakeLists.txt (names from plus.toml)"
#endif
#define PLUS_STR_(x) #x
#define PLUS_STR(x) PLUS_STR_(x)
#define PLUS_ENV(key) PLUS_STR(PLUS_ENVP) "_" key
