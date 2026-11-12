package agent

import "testing"

func TestPlanStepFromLine(t *testing.T) {
	cases := []struct {
		line     string
		wantStep string
		wantOK   bool
	}{
		{line: "1. Read the failing test", wantStep: "1. Read the failing test", wantOK: true},
		{line: "- locate the failing test", wantStep: "locate the failing test", wantOK: true},
		{line: "* locate the failing test", wantStep: "locate the failing test", wantOK: true},
		{line: "  • summarise the root cause", wantStep: "summarise the root cause", wantOK: true},
		{line: "### 3. Update the parser", wantStep: "3. Update the parser", wantOK: true},
		{line: "-", wantStep: "", wantOK: false},
		{line: "```", wantStep: "", wantOK: false},
		{line: "this line is not a list item", wantStep: "", wantOK: false},
	}

	for _, tc := range cases {
		step, ok := planStepFromLine(tc.line)
		if ok != tc.wantOK || step != tc.wantStep {
			t.Errorf("planStepFromLine(%q) = (%q, %v), want (%q, %v)", tc.line, step, ok, tc.wantStep, tc.wantOK)
		}
	}
}
