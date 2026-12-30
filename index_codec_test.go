package search_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/kelindar/search"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestReadFromPreservesIndexOnError(t *testing.T) {
	current := search.NewIndex[string]()
	current.Add([]float32{1, 0}, "original")

	replacement := search.NewIndex[string]()
	replacement.Add([]float32{1, 0, 0}, "first")
	replacement.Add([]float32{0, 1, 0}, "second")
	var encoded bytes.Buffer
	_, err := replacement.WriteTo(&encoded)
	require.NoError(t, err)

	// The first entry can be fully decoded before the last value is cut off.
	_, err = current.ReadFrom(bytes.NewReader(encoded.Bytes()[:encoded.Len()-1]))
	require.Error(t, err)
	require.Equal(t, 1, current.Len())
	assert.Equal(t, "original", current.Search([]float32{1, 0}, 1)[0].Value)

	_, err = current.ReadFrom(&encoded)
	require.NoError(t, err)
	require.Equal(t, 2, current.Len())
	assert.Equal(t, "second", current.Search([]float32{0, 1, 0}, 1)[0].Value)
}

func TestCodecFailures(t *testing.T) {
	for _, binary := range []bool{false, true} {
		t.Run(fmt.Sprint(binary), func(t *testing.T) {
			var encoded bytes.Buffer
			strings := search.NewIndex[string]()
			strings.Add([]float32{1, 0}, "cat")
			blobs := search.NewIndex[[]byte]()
			blobs.Add([]float32{1, 0}, []byte("cat"))
			write := strings.WriteTo
			read := strings.ReadFrom
			if binary {
				write, read = blobs.WriteTo, blobs.ReadFrom
			}
			n, err := write(&encoded)
			require.NoError(t, err)
			assert.Equal(t, int64(encoded.Len()), n)
			for cutoff := 0; cutoff < encoded.Len(); cutoff++ {
				_, err := read(bytes.NewReader(encoded.Bytes()[:cutoff]))
				assert.Error(t, err, "truncated at byte %d", cutoff)
			}
			n, err = read(bytes.NewReader(encoded.Bytes()))
			require.NoError(t, err)
			assert.Equal(t, int64(encoded.Len()), n)
			failure := errors.New("write failed")
			for cutoff := 0; cutoff < encoded.Len(); cutoff++ {
				_, err := write(&limitedWriter{remaining: cutoff, err: failure})
				assert.ErrorIs(t, err, failure, "writer failed at byte %d", cutoff)
			}
		})
	}
	index := search.NewIndex[string]()
	_, err := index.ReadFrom(bytes.NewReader([]byte{1}))
	assert.EqualError(t, err, "unsupported version: 1")
	_, err = index.ReadFrom(bytes.NewReader([]byte{2, 0, 1}))
	assert.Error(t, err)
	path := filepath.Join(t.TempDir(), "missing", "index.bin")
	assert.Error(t, index.ReadFile(path))
	assert.Error(t, index.WriteFile(path))
	path = filepath.Join(t.TempDir(), "corrupt.bin")
	require.NoError(t, os.WriteFile(path, []byte("invalid compressed index"), 0600))
	assert.Error(t, index.ReadFile(path))
}

func TestEmptyIndex(t *testing.T) {
	var encoded bytes.Buffer
	_, err := search.NewIndex[int]().WriteTo(&encoded)
	require.NoError(t, err)
	var index search.Index[int]
	_, err = index.ReadFrom(&encoded)
	require.NoError(t, err)
	assert.Zero(t, index.Len())
	index.Add([]float32{1}, 42)
	assert.Equal(t, 1, index.Len())
}

type limitedWriter struct {
	remaining int
	err       error
}

func (w *limitedWriter) Write(p []byte) (int, error) {
	if len(p) > w.remaining {
		n := w.remaining
		w.remaining = 0
		return n, w.err
	}
	w.remaining -= len(p)
	return len(p), nil
}

func TestCodecVectors(t *testing.T) {
	input := search.NewIndex[int]()
	input.Add([]float32{1, 0}, 42)
	var encoded bytes.Buffer
	_, err := input.WriteTo(&encoded)
	require.NoError(t, err)
	require.Len(t, encoded.Bytes(), 3+34)
	assert.Equal(t, []byte{2, 2, 1}, encoded.Bytes()[:3])
	output := search.NewIndex[int]()
	_, err = output.ReadFrom(&encoded)
	require.NoError(t, err)
	// Only string and byte slice values are persisted; other types retain vectors.
	results := output.Search([]float32{1, 0}, 1)
	require.Len(t, results, 1)
	assert.Zero(t, results[0].Value)
	assert.InDelta(t, 1, results[0].Relevance, 0.001)
	assert.Panics(t, func() { output.Search([]float32{1, 0, 0}, 1) })
}

// A custom provider needs no imports from llama or openai.
type customProvider struct{}

func (customProvider) EmbedText(ctx context.Context, text string) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Replace this demonstration mapping with your embedding service.
	if text == "cat" {
		return []float32{1, 0}, nil
	}
	return []float32{0, 1}, nil
}

func ExampleIndex() {
	provider := customProvider{}
	index := search.NewIndex[string]()
	for _, text := range []string{"cat", "dog"} {
		vector, err := provider.EmbedText(context.Background(), text)
		if err != nil {
			panic(err)
		}
		index.Add(vector, text)
	}
	query, err := provider.EmbedText(context.Background(), "cat")
	if err != nil {
		panic(err)
	}
	fmt.Println(index.Search(query, 1)[0].Value)
	// Output: cat
}
