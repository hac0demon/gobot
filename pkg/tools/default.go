package tools

func RegisterDefaultTools(r *Registry) {
	// Base & File Tools
	r.Register(&RunTerminalCommandTool{})
	r.Register(&ReadLocalFileTool{})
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
	r.Register(&ShellExecTool{})
	r.Register(&JournalTool{})

	// Phase 3: Code Editor & GitHub
	r.Register(&CodeEditorTool{})
	r.Register(&RegexEditTool{})
}
