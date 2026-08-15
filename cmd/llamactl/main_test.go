package main

import (
	"math"
	"testing"
)

func TestParseIntRejectsTrailingText(t *testing.T) {
	if _, err := parseInt("8888junk"); err == nil {
		t.Fatal("parseInt accepted trailing text")
	}
}

func TestParseFloatRejectsTrailingText(t *testing.T) {
	if _, err := parseFloat("0.7junk"); err == nil {
		t.Fatal("parseFloat accepted trailing text")
	}
}

func TestParseFloatSupportsFiniteValues(t *testing.T) {
	value, err := parseFloat("0.7")
	if err != nil || value != 0.7 || math.IsNaN(value) || math.IsInf(value, 0) {
		t.Fatalf("parseFloat returned %v, %v", value, err)
	}
}

func TestIsUpdateOnlyCommand(t *testing.T) {
	if !isUpdateOnlyCommand([]string{"--update"}) {
		t.Fatal("expected standalone --update to be recognized")
	}
	if isUpdateOnlyCommand([]string{"gen", "--update"}) {
		t.Fatal("did not expect a model launch command to be update-only")
	}
}
