// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

package main

import (
	"context"
	"os"

	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/cli"
)

func main() {
	app := cli.NewApp()
	os.Exit(app.Run(context.Background(), os.Args[1:]))
}
