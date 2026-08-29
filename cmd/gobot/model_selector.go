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

func fetchV1Models(client *http.Client) ([]agent.V1ModelItem, error) {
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

	var res agent.V1ModelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
		return nil, err
	}

	var models []agent.V1ModelItem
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

func fetchApiV1Models(client *http.Client) ([]agent.ApiV1ModelItem, error) {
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

	var res agent.ApiV1ModelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
		return nil, err
	}

	var models []agent.ApiV1ModelItem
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

// getActiveModelInfo queries the server and matches against modelsCfg.DefaultLocalModel
func getActiveModelInfo(client *http.Client, defaultModelID string) (string, int, error) {
	baseURL := agent.GetBaseURL()

	// 1. Check native LM Studio endpoint (/api/v1/models) for explicit loaded instances
	rootURL := strings.TrimSuffix(baseURL, "/v1")
	endpoint := strings.TrimSuffix(rootURL, "/") + "/api/v1/models"
	if resp, err := client.Get(endpoint); err == nil {
		defer resp.Body.Close()
		var res agent.ApiV1ModelsResponse
		if json.NewDecoder(resp.Body).Decode(&res) == nil {
			for _, m := range res.Models {
				// Prioritize explicitly loaded instances
				if len(m.LoadedInstances) > 0 {
					mID := m.Key
					if mID == "" {
						mID = m.SelectedVariant
					}
					ctxLen := m.LoadedInstances[0].Config.ContextLength
					if ctxLen <= 0 {
						ctxLen = m.MaxContextLength
					}
					return mID, ctxLen, nil
				}
			}
		}
	}

	// 2. Check OpenAI-compatible endpoint (/v1/models) used by MLX servers
	if fullURL, err := url.JoinPath(baseURL, "models"); err == nil {
		if resp, err := client.Get(fullURL); err == nil {
			defer resp.Body.Close()
			var res agent.V1ModelsResponse
			if json.NewDecoder(resp.Body).Decode(&res) == nil && len(res.Data) > 0 {
				// Priority A: Try to match configured DefaultLocalModel in the server's list
				for _, m := range res.Data {
					if m.ID == defaultModelID {
						ctxLen := m.ContextLen()
						if ctxLen <= 0 {
							ctxLen = 32768
						}
						return m.ID, ctxLen, nil
					}
				}

				// Priority B: Fallback to the first model entry if defaultModelID isn't found
				firstModel := res.Data[0]
				ctxLen := firstModel.ContextLen()
				if ctxLen <= 0 {
					ctxLen = 32768
				}
				return firstModel.ID, ctxLen, nil
			}
		}
	}

	// 3. Fallback if server returns no model metadata
	if defaultModelID != "" {
		return defaultModelID, 32768, nil
	}

	return "", 0, fmt.Errorf("could not detect active or available models from %s", baseURL)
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
