package config

import "testing"

func TestNodePrefixRootFindsToolchainRoot(t *testing.T) {
	prefix := nodePrefixRoot("/home/x/node-versions/v1/installation/lib/node_modules/pkg/dist/index.js")
	if prefix != "/home/x/node-versions/v1/installation" {
		t.Fatalf("nodePrefixRoot = %q", prefix)
	}
	if nodePrefixRoot("/tmp/plain/executable") != "" {
		t.Fatal("a non-module path must not report a toolchain root")
	}
}
