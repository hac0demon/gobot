package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

type ExternalToolConfig struct {
	Command string   `json:"command"`
	Args    []string `json:"args"`
}

type ModelsConfig struct {
	RoutingModel      string             `json:"routing_model"`
	DefaultLocalModel string             `json:"default_local_model"`
	ComplexLocalModel string             `json:"complex_local_model"`
	ExternalTool      ExternalToolConfig `json:"external_tool"`
}

// GetConfigPath returns the absolute path to ~/.gobot/models.json
func GetConfigPath() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".gobot", "models.json")
}

// LoadModelsConfig loads ~/.gobot/models.json or auto-generates it with default models
func LoadModelsConfig() (*ModelsConfig, error) {
	configPath := GetConfigPath()
	dir := filepath.Dir(configPath)
	_ = os.MkdirAll(dir, 0755)

	if _, err := os.Stat(configPath); os.IsNotExist(err) {
		defaultCfg := &ModelsConfig{
			RoutingModel:      "broadcom/gemma-4-e2b",
			DefaultLocalModel: "broadcom/gemma-4-26b-a4b",
			ComplexLocalModel: "broadcom/gemma-4-31b",
			ExternalTool: ExternalToolConfig{
				Command: "claude",
				Args:    []string{"-p"},
			},
		}

		data, err := json.MarshalIndent(defaultCfg, "", "  ")
		if err == nil {
			_ = os.WriteFile(configPath, data, 0644)
		}
		return defaultCfg, nil
	}

	data, err := os.ReadFile(configPath)
	if err != nil {
		return nil, err
	}

	var cfg ModelsConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed parsing models.json: %w", err)
	}

	return &cfg, nil
}
