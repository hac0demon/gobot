package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"

	"gobot/pkg/agent"
	gobotCtx "gobot/pkg/context"
)

type V1ModelItem struct {
	ID            string `json:"id"`
	Object        string `json:"object"`
	Created       int64  `json:"created"`
	OwnedBy       string `json:"owned_by"`
	ContextLength int64  `json:"context_length,omitempty"`
	ContextSize   int64  `json:"context_size,omitempty"`
}

type V1ModelsResponse struct {
	Object string        `json:"object"`
	Data   []V1ModelItem `json:"data"`
}

type ApiV1Quantization struct {
	Name string `json:"name"`
}

type ApiV1InstanceConfig struct {
	ContextLength int `json:"context_length"`
}

type ApiV1LoadedInstance struct {
	ID     string              `json:"id"`
	Config ApiV1InstanceConfig `json:"config"`
}

type ApiV1ModelItem struct {
	Type             string                `json:"type"`
	Key              string                `json:"key"`
	DisplayName      string                `json:"display_name"`
	Quantization     ApiV1Quantization     `json:"quantization"`
	MaxContextLength int                   `json:"max_context_length"`
	SelectedVariant  string                `json:"selected_variant"`
	LoadedInstances  []ApiV1LoadedInstance `json:"loaded_instances"`
}

type ApiV1ModelsResponse struct {
	Models []ApiV1ModelItem `json:"models"`
}

func (m V1ModelItem) ContextLen() int {
	if m.ContextSize > 0 {
		return int(m.ContextSize)
	}
	return int(m.ContextLength)
}

func (m ApiV1ModelItem) ModelID() string {
	if m.Key != "" {
		return m.Key
	}
	return m.SelectedVariant
}

func (m ApiV1ModelItem) ContextLen() int {
	if len(m.LoadedInstances) > 0 && m.LoadedInstances[0].Config.ContextLength > 0 {
		return m.LoadedInstances[0].Config.ContextLength
	}
	return m.MaxContextLength
}

func fetchV1Models(client *http.Client) ([]V1ModelItem, error) {
	fullURL, err := url.JoinPath(agent.GetBaseURL(), "models")
	if err != nil {
		return nil, err
	}

	resp, err := client.Get(fullURL)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("status code %d", resp.StatusCode)
	}

	var res V1ModelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
		return nil, err
	}

	var models []V1ModelItem
	for _, m := range res.Data {
		if m.Object == "model" || m.Object == "" {
			models = append(models, m)
		}
	}

	if len(models) == 0 {
		return nil, fmt.Errorf("no models found")
	}
	return models, nil
}

func fetchApiV1Models(client *http.Client) ([]ApiV1ModelItem, error) {
	rootURL := strings.TrimSuffix(agent.GetBaseURL(), "/v1")
	endpoint := strings.TrimSuffix(rootURL, "/") + "/api/v1/models"

	resp, err := client.Get(endpoint)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("status code %d", resp.StatusCode)
	}

	var res ApiV1ModelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
		return nil, err
	}

	var models []ApiV1ModelItem
	for _, m := range res.Models {
		if m.Type == "llm" {
			models = append(models, m)
		}
	}

	if len(models) == 0 {
		return nil, fmt.Errorf("no models found")
	}
	return models, nil
}

func getActiveModelInfo(client *http.Client) (string, int, error) {
	var v1ModelID string

	// 1. Check standard OpenAI /v1/models endpoint
	if models, err := fetchV1Models(client); err == nil && len(models) > 0 {
		v1ModelID = models[0].ID
		if ctxLen := models[0].ContextLen(); ctxLen > 0 {
			return v1ModelID, ctxLen, nil
		}
	}

	// 2. Query native LM Studio /api/v1/models endpoint if /v1 returned context_length == 0
	if models, err := fetchApiV1Models(client); err == nil && len(models) > 0 {
		for _, m := range models {
			if len(m.LoadedInstances) > 0 && m.ContextLen() > 0 {
				modelID := m.ModelID()
				if v1ModelID != "" {
					modelID = v1ModelID
				}
				return modelID, m.ContextLen(), nil
			}
		}
		if ctxLen := models[0].ContextLen(); ctxLen > 0 {
			modelID := models[0].ModelID()
			if v1ModelID != "" {
				modelID = v1ModelID
			}
			return modelID, ctxLen, nil
		}
	}

	// 3. Default fallback context length if model ID was discovered but context length is unannounced
	if v1ModelID != "" {
		return v1ModelID, 32768, nil
	}

	return "", 0, fmt.Errorf("no models currently loaded or available")
}

func handleModelCommand(client *http.Client, currentModelID *string, currentMaxContext *int, ctxManager *gobotCtx.ContextManager) {
	if models, err := fetchV1Models(client); err == nil {
		fmt.Println("\n--- Available Models (/v1) ---")
		for i, m := range models {
			fmt.Printf("%d. %s (Context: %d)\n", i+1, m.ID, m.ContextLen())
		}

		if choice, done := DoSelection(len(models)); !done {
			selected := models[choice-1]
			*currentModelID = selected.ID
			*currentMaxContext = selected.ContextLen()
			if *currentMaxContext <= 0 {
				*currentMaxContext = 32768
			}
			ctxManager.SetMaxTokens(*currentMaxContext)
			fmt.Printf("\033[32m✔ Active model updated to: %s (Max Context: %d tokens)\033[0m\n", *currentModelID, *currentMaxContext)
		}
		return
	}

	models, err := fetchApiV1Models(client)
	if err != nil {
		fmt.Printf("\033[31mError fetching model list: %v\033[0m\n", err)
		return
	}

	fmt.Println("\n--- Available LM Studio Models (/api/v1) ---")
	for i, m := range models {
		quant := m.Quantization.Name
		if quant == "" {
			quant = "N/A"
		}
		fmt.Printf("%d. %s:%s:Context - %d\n", i+1, m.DisplayName, quant, m.ContextLen())
	}

	if choice, done := DoSelection(len(models)); !done {
		selected := models[choice-1]
		*currentModelID = selected.ModelID()
		*currentMaxContext = selected.ContextLen()
		if *currentMaxContext <= 0 {
			*currentMaxContext = 32768
		}
		ctxManager.SetMaxTokens(*currentMaxContext)
		fmt.Printf("\033[32m✔ Active model updated to: %s (Max Context: %d tokens)\033[0m\n", *currentModelID, *currentMaxContext)
	}
}

func DoSelection(llmModelsCount int) (int, bool) {
	fmt.Println("----------------------------------")
	fmt.Print("Select model number to use (or Enter to cancel): ")

	reader := bufio.NewReader(os.Stdin)
	input, _ := reader.ReadString('\n')
	input = strings.TrimSpace(input)

	var choice int
	if _, err := fmt.Sscanf(input, "%d", &choice); err != nil || choice < 1 || choice > llmModelsCount {
		return 0, true
	}
	return choice, false
}
