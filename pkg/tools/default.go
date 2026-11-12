package tools

func RegisterDefaultTools(r *Registry) {
	registerDefaultTools(r, nil)
}

// RegisterDefaultToolsWithSandbox registers the normal tool set with the
// opt-in sandbox attached to foreground shell tools.
func RegisterDefaultToolsWithSandbox(r *Registry, sandbox *ShellSandbox) {
	registerDefaultTools(r, sandbox)
}

func registerDefaultTools(r *Registry, sandbox *ShellSandbox) {
	// Base & File Tools
	r.Register(&RunTerminalCommandTool{Sandbox: sandbox})
	r.Register(&ReadFilesBatchTool{})
	r.RegisterMulti(&FileWriteTools{})
	r.Register(&FindFilesTool{})
	r.Register(&SearchGrepTool{})
	r.Register(&ASTSearchTool{})
	r.Register(&FuzzyFindTool{})
	r.Register(&ProcessDataQueryTool{})

	// Phase 1: Web & Network
	r.Register(&WebSearchTool{})
	r.Register(&OpenURLTool{})
	r.Register(NewWebExtractTool("web_extract"))
	r.Register(&CurlTool{})

	// Phase 2: System Inspection & Logs
	r.Register(&FileSystemTool{})
	r.Register(&ShellExecTool{Sandbox: sandbox})
	r.Register(&JournalTool{})

	// Phase 3: Code Editor & GitHub
	r.Register(&CodeEditorTool{})
	r.Register(&RegexEditTool{})
	// Fused edit + verification: registered (visible in the full profile) but
	// not in the compact core set, so compact sessions opt in via discover_tools.
	r.Register(&EditAndVerifyTool{Registry: r})
}
