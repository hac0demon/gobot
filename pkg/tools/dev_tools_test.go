package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestBatchWriteFilesTool_Execute(t *testing.T) {
	tmpDir, err := os.MkdirTemp("", "gobot_batch_test_*")
	if err != nil {
		t.Fatalf("failed to create temp dir: %v", err)
	}
	defer os.RemoveAll(tmpDir)

	targetFile := filepath.Join(tmpDir, "deploy.sh")
	tool := &BatchWriteFilesTool{}

	tests := []struct {
		name    string
		payload string
		wantErr bool
	}{
		{
			name: "Standard JSON Payload",
			payload: fmt.Sprintf(`{
				"files": [
					{"filepath": "%s", "content": "#!/bin/bash\necho Hello"}
				]
			}`, targetFile),
			wantErr: false,
		},
		{
			name:    "Gemma 4 Pseudo Tokens and Unquoted Keys",
			payload: fmt.Sprintf(`{files:[{content:<|"|>#!/bin/bash\nUSERNAME="vmware"\n<|"|>,filepath:<|"|>%s<|"|>}]}`, targetFile),
			wantErr: false,
		},
		{
			name: "Unescaped Raw Newlines and Internal Quotes",
			payload: fmt.Sprintf(`{"files":[{"content":"#!/bin/bash
USER="vmware-system-user"
PASS="VMware1!VMware1!"
echo "Done"","filepath":"%s"}]}`, targetFile),
			wantErr: false,
		},
		{
			name:    "Array Wrapped Payload",
			payload: fmt.Sprintf(`[{"files":[{"filepath":"%s","content":"echo test"}]}]`, targetFile),
			wantErr: false,
		},
		{
			name:    "Single File Direct Payload",
			payload: fmt.Sprintf(`{"filepath":"%s","content":"single test"}`, targetFile),
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res, err := tool.Execute(context.Background(), json.RawMessage(tt.payload))
			if (err != nil) != tt.wantErr {
				t.Errorf("Execute() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !tt.wantErr && (res == "" || res == "Error: No valid file entries provided.") {
				t.Errorf("Execute() unexpected empty result: %s", res)
			}
		})
	}
}
