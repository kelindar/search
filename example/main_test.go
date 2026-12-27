//go:build integration

package main

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDatasetSearch(t *testing.T) {
	const query = "A group of kids is playing in a yard and an old man is standing in the background"
	var out strings.Builder
	run(strings.NewReader(query+"\nexit\n"), &out)
	assert.Contains(t, out.String(), query)
	assert.Equal(t, 1, strings.Count(out.String(), "results found"))
}
