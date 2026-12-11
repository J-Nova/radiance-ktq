// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode, keptn42, and the radiance contributors
#pragma once
#include "../../common/r4d_chain.h"

/* Chained launch cap for libr4d_ricursive: up to 64 token rows. */
constexpr long long kR4dChainMaxRows = 64;
inline bool r4d_chain_rows_ok(long long rows) { return rows <= kR4dChainMaxRows; }
