package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

// ToolProfile chooses which schemas are sent to the model. Registration and
// execution remain unchanged, so selecting a smaller request surface never
// deletes tools or changes their authorization behavior.
type ToolProfile string

const (
	ToolProfileFull    ToolProfile = "full"
	ToolProfileCompact ToolProfile = "compact"
)

// Bounds for the discover_tools "list" payload so it cannot serialize every
// registered schema without limit.
const (
	maxDiscoverListItems   = 100
	maxDiscoverSchemaItems = 40
)

var compactCoreTools = map[string]bool{
	"run_terminal_command": true,
	"read_local_file":      true,
	"read_files_batch":     true,
	"write_file":           true,
	"batch_write_files":    true,
	"find_files":           true,
	"search_grep":          true,
	"apply_patch":          true,
	"ask_user":             true,
	"report_task_status":   true,
	"read_tool_artifact":   true,
	"search_tool_artifact": true,
	"discover_tools":       true,
	"shell_job_start":      true,
	"shell_job_poll":       true,
	"shell_job_read":       true,
	"shell_job_write":      true,
	"shell_job_stop":       true,
	"shell_job_list":       true,
}

// GetDefinitionsForProfile returns a stable schema list for the selected profile.
// Explicitly enabled names extend compact mode. Full mode already includes all
// registered tools; unknown profile or enabled names are reported to the caller.
func (r *Registry) GetDefinitionsForProfile(profile ToolProfile, enabled []string) ([]ToolDefinition, error) {
	if profile == "" {
		profile = ToolProfileFull
	}
	if profile != ToolProfileFull && profile != ToolProfileCompact {
		return nil, fmt.Errorf("unknown tool profile %q (choose %q or %q)", profile, ToolProfileFull, ToolProfileCompact)
	}
	selected := make(map[string]bool)
	if profile == ToolProfileCompact {
		for name := range compactCoreTools {
			selected[name] = true
		}
	}
	for _, name := range enabled {
		if _, ok := r.entries[name]; !ok {
			return nil, fmt.Errorf("tool %q is not registered; use ListToolNames to discover available tools", name)
		}
		selected[name] = true
	}
	if profile == ToolProfileFull {
		return append([]ToolDefinition(nil), r.definitions...), nil
	}
	definitions := make([]ToolDefinition, 0, len(selected))
	for _, definition := range r.definitions {
		if selected[definition.Function.Name] {
			definitions = append(definitions, definition)
		}
	}
	return definitions, nil
}

// ListToolNames exposes registered tools for explicit discovery and selection.
func (r *Registry) ListToolNames() []string {
	names := make([]string, 0, len(r.entries))
	for name := range r.entries {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// ToolProfileState is shared by all loop copies for one session. Enabling an
// optional tool changes schemas on the next request, which also changes the
// prompt prefix and is therefore an intentional cache-prefix change.
type ToolProfileState struct {
	mu         sync.RWMutex
	profile    ToolProfile
	enabled    map[string]bool
	sessionDir string
}

type toolProfileStateFile struct {
	Profile ToolProfile `json:"profile"`
	Enabled []string    `json:"enabled_tools,omitempty"`
}

func NewToolProfileState(profile ToolProfile, sessionDir string) (*ToolProfileState, error) {
	if profile == "" {
		profile = ToolProfileFull
	}
	if profile != ToolProfileFull && profile != ToolProfileCompact {
		return nil, fmt.Errorf("unknown tool profile %q", profile)
	}
	state := &ToolProfileState{profile: profile, enabled: make(map[string]bool), sessionDir: sessionDir}
	if sessionDir == "" {
		return state, nil
	}
	data, err := os.ReadFile(filepath.Join(sessionDir, "tool_profile.json"))
	if errors.Is(err, os.ErrNotExist) {
		return state, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read tool profile state: %w", err)
	}
	var saved toolProfileStateFile
	if err := json.Unmarshal(data, &saved); err != nil {
		return nil, fmt.Errorf("decode tool profile state: %w", err)
	}
	if saved.Profile != "" {
		if saved.Profile != ToolProfileFull && saved.Profile != ToolProfileCompact {
			return nil, fmt.Errorf("saved tool profile %q is invalid", saved.Profile)
		}
		state.profile = saved.Profile
	}
	for _, name := range saved.Enabled {
		state.enabled[name] = true
	}
	return state, nil
}

func (s *ToolProfileState) Profile() ToolProfile {
	if s == nil {
		return ToolProfileFull
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.profile
}

func (s *ToolProfileState) EnabledNames() []string {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	names := make([]string, 0, len(s.enabled))
	for name := range s.enabled {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func (s *ToolProfileState) Definitions(registry *Registry) ([]ToolDefinition, error) {
	if s == nil {
		return registry.GetDefinitionsForProfile(ToolProfileFull, nil)
	}
	return registry.GetDefinitionsForProfile(s.Profile(), s.EnabledNames())
}

func (s *ToolProfileState) Enable(registry *Registry, names []string) error {
	if s == nil {
		return errors.New("tool profile state is unavailable")
	}
	for _, name := range names {
		if registry == nil || registry.Get(name) == nil {
			return fmt.Errorf("tool %q is not registered; list tools to discover available names", name)
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	next := make(map[string]bool, len(s.enabled)+len(names))
	for name := range s.enabled {
		next[name] = true
	}
	for _, name := range names {
		next[name] = true
	}
	if err := s.saveLocked(s.profile, next); err != nil {
		return err
	}
	s.enabled = next
	return nil
}

func (s *ToolProfileState) SetProfile(profile ToolProfile) error {
	if s == nil {
		return errors.New("tool profile state is unavailable")
	}
	if profile != ToolProfileFull && profile != ToolProfileCompact {
		return fmt.Errorf("unknown tool profile %q", profile)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.saveLocked(profile, s.enabled); err != nil {
		return err
	}
	s.profile = profile
	return nil
}

func (s *ToolProfileState) saveLocked(profile ToolProfile, enabled map[string]bool) error {
	if s.sessionDir == "" {
		return nil
	}
	if err := os.MkdirAll(s.sessionDir, 0700); err != nil {
		return err
	}
	state := toolProfileStateFile{Profile: profile}
	for name := range enabled {
		state.Enabled = append(state.Enabled, name)
	}
	sort.Strings(state.Enabled)
	data, err := json.MarshalIndent(state, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(s.sessionDir, ".tool-profile-*.tmp")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := tmp.Chmod(0600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), filepath.Join(s.sessionDir, "tool_profile.json"))
}

type DiscoverToolsTool struct {
	Registry *Registry
	State    *ToolProfileState
}

func NewDiscoverToolsTool(registry *Registry, state *ToolProfileState) *DiscoverToolsTool {
	return &DiscoverToolsTool{Registry: registry, State: state}
}

func (t *DiscoverToolsTool) Name() string      { return "discover_tools" }
func (t *DiscoverToolsTool) IsDangerous() bool { return false }
func (t *DiscoverToolsTool) Definition() ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{
		Name: t.Name(), Description: "List registered tools or enable named tools for later requests in this session. Enabling a tool only adds its schema; normal authorization still applies.",
		Parameters: map[string]any{"type": "object", "properties": map[string]any{
			"action": map[string]any{"type": "string", "enum": []string{"list", "enable"}},
			"names":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Registered tool names to enable for subsequent requests."},
		}, "required": []string{"action"}},
	}}
}

func (t *DiscoverToolsTool) Execute(_ context.Context, raw json.RawMessage) (string, error) {
	var args struct {
		Action string   `json:"action"`
		Names  []string `json:"names"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", err
	}
	if t.Registry == nil || t.State == nil {
		return "", errors.New("tool discovery is unavailable outside a session")
	}
	switch strings.ToLower(strings.TrimSpace(args.Action)) {
	case "list":
		enabled := make(map[string]bool)
		for _, name := range t.State.EnabledNames() {
			enabled[name] = true
		}
		activeDefinitions, err := t.State.Definitions(t.Registry)
		if err != nil {
			return "", err
		}
		for _, definition := range activeDefinitions {
			enabled[definition.Function.Name] = true
		}
		definitions := make(map[string]ToolDefinition)
		for _, definition := range t.Registry.GetDefinitions() {
			definitions[definition.Function.Name] = definition
		}
		// Bound the payload: list at most maxDiscoverListItems tools, and only
		// embed full schemas when the whole registry is small enough to fit.
		names := t.Registry.ListToolNames()
		schemasIncluded := len(names) <= maxDiscoverSchemaItems
		items := make([]map[string]any, 0, len(names))
		for i, name := range names {
			if i >= maxDiscoverListItems {
				break
			}
			definition := definitions[name]
			item := map[string]any{"name": name, "description": definition.Function.Description, "enabled": enabled[name]}
			if schemasIncluded {
				item["schema"] = definition
			}
			items = append(items, item)
		}
		payload, err := json.Marshal(map[string]any{
			"profile":          t.State.Profile(),
			"tools":            items,
			"count":            len(names),
			"returned":         len(items),
			"truncated":        len(items) < len(names),
			"schemas_included": schemasIncluded,
			"hint":             "Use action=enable with registered names; the new schemas are available on the next model request.",
		})
		return string(payload), err
	case "enable":
		if len(args.Names) == 0 {
			return "", errors.New("names must contain at least one registered tool")
		}
		if err := t.State.Enable(t.Registry, args.Names); err != nil {
			return "", err
		}
		payload, err := json.Marshal(map[string]any{"enabled": args.Names, "available_on": "next_request", "profile": t.State.Profile()})
		return string(payload), err
	default:
		return "", fmt.Errorf("unknown action %q; choose list or enable", args.Action)
	}
}
