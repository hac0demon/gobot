package experience

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type Item struct {
	ID           string    `json:"id"`
	TaskCategory string    `json:"task_category"`
	Outcome      string    `json:"outcome"` // "positive" or "negative"
	Trigger      string    `json:"trigger"`
	Lesson       string    `json:"lesson"`
	CreatedAt    time.Time `json:"created_at"`
}

type Store struct {
	mu       sync.RWMutex
	filePath string
	items    []Item
}

// NewStore initializes storage at ~/.gobot/experience.json (or a fallback local folder).
func NewStore(customPath string) (*Store, error) {
	targetPath := customPath
	if targetPath == "" {
		homeDir, err := os.UserHomeDir()
		if err != nil {
			targetPath = filepath.Join(".gobot", "experience.json")
		} else {
			targetPath = filepath.Join(homeDir, ".gobot", "experience.json")
		}
	}

	store := &Store{
		filePath: targetPath,
		items:    make([]Item, 0),
	}

	if err := store.load(); err != nil {
		return nil, err
	}

	return store, nil
}

func (s *Store) load() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	dir := filepath.Dir(s.filePath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed creating experience directory: %w", err)
	}

	data, err := os.ReadFile(s.filePath)
	if os.IsNotExist(err) {
		s.items = []Item{}
		return nil
	} else if err != nil {
		return fmt.Errorf("failed reading experience store: %w", err)
	}

	if len(data) == 0 {
		s.items = []Item{}
		return nil
	}

	if err := json.Unmarshal(data, &s.items); err != nil {
		return fmt.Errorf("corrupt experience store JSON: %w", err)
	}

	return nil
}

func (s *Store) saveLocked() error {
	data, err := json.MarshalIndent(s.items, "", "  ")
	if err != nil {
		return fmt.Errorf("failed encoding experience records: %w", err)
	}

	if err := os.WriteFile(s.filePath, data, 0644); err != nil {
		return fmt.Errorf("failed persisting experience file: %w", err)
	}

	return nil
}

// Add appends a new experience record.
func (s *Store) Add(category, outcome, trigger, lesson string) (*Item, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	item := Item{
		ID:           fmt.Sprintf("exp_%d", time.Now().UnixNano()),
		TaskCategory: strings.ToLower(strings.TrimSpace(category)),
		Outcome:      strings.ToLower(strings.TrimSpace(outcome)),
		Trigger:      strings.TrimSpace(trigger),
		Lesson:       strings.TrimSpace(lesson),
		CreatedAt:    time.Now(),
	}

	s.items = append(s.items, item)
	if err := s.saveLocked(); err != nil {
		return nil, err
	}

	return &item, nil
}

// Query searches stored experiences by matching query keywords against category, trigger, or lesson.
func (s *Store) Query(query string) []Item {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if strings.TrimSpace(query) == "" {
		return s.items
	}

	tokens := strings.Fields(strings.ToLower(query))
	var results []Item

	for _, item := range s.items {
		searchable := fmt.Sprintf("%s %s %s %s", item.TaskCategory, item.Outcome, item.Trigger, item.Lesson)
		searchable = strings.ToLower(searchable)

		match := false
		for _, token := range tokens {
			if strings.Contains(searchable, token) {
				match = true
				break
			}
		}

		if match {
			results = append(results, item)
		}
	}

	return results
}

// All returns all stored experiences.
func (s *Store) All() []Item {
	s.mu.RLock()
	defer s.mu.RUnlock()

	cpy := make([]Item, len(s.items))
	copy(cpy, s.items)
	return cpy
}
