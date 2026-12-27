// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package search

import (
	"fmt"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func BenchmarkIndex(b *testing.B) {
	index := loadIndex(b)
	queries := make([]Vector, 1000)
	for i := range queries {
		queries[i] = make(Vector, index.dims)
		index.arr[i].Vector.Decode(queries[i])
	}

	b.Run("search", func(b *testing.B) {
		query := make(Vector, index.dims)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			copy(query, queries[i%len(queries)])
			_ = index.Search(query, 5)
		}
	})
}

func TestIndex(t *testing.T) {
	index := loadIndex(t)
	require.Equal(t, 4802, index.Len())
	require.Equal(t, 384, index.dims)
	assert.Len(t, index.arr[0].Vector.Bytes(), 408)

	query := make(Vector, index.dims)
	for i := 0; i < 1000; i++ {
		record := index.arr[i]
		record.Vector.Decode(query)
		results := index.Search(query, 5)
		require.Len(t, results, 5)
		assert.InDelta(t, 1, results[0].Relevance, 0.01)
		for j := 1; j < len(results); j++ {
			assert.GreaterOrEqual(t, results[j-1].Relevance, results[j].Relevance)
		}
	}
}

func TestQuantization(t *testing.T) {
	for _, dims := range []int{2, 31, 32, 33, 65} {
		t.Run(fmt.Sprint(dims), func(t *testing.T) {
			index := NewIndex[string]()
			v := make(Vector, dims, dims+32)
			v[0], v[dims-1] = 3, 4
			backing := v[:cap(v)]
			backing[dims] = 42
			index.Add(v, "diagonal")
			assert.Equal(t, float32(42), backing[dims])

			clear(v)
			v[dims-1] = 1
			index.Add(v, "axis")
			results := index.Search(v, 2)
			require.Len(t, results, 2)
			assert.Equal(t, "axis", results[0].Value)
			assert.Equal(t, "diagonal", results[1].Value)
			assert.InDelta(t, 0.8, results[1].Relevance, 0.005)
		})
	}
}

func TestDimensions(t *testing.T) {
	index := NewIndex[int]()
	index.Add(Vector{1, 0}, 1)
	v := Vector{3, 4, 0}
	assert.Panics(t, func() { index.Add(v, 2) })
	assert.Panics(t, func() { index.Search(v, 1) })
	assert.Equal(t, Vector{3, 4, 0}, v)
	assert.Equal(t, 1, index.Len())
}

func TestSearchLimits(t *testing.T) {
	index := NewIndex[string]()
	assert.Empty(t, index.Search(Vector{1, 0}, 3))
	vector := Vector{3, 4}
	index.Add(vector, "diagonal")
	assert.InDeltaSlice(t, Vector{0.6, 0.8}, vector, 1e-6)
	index.Add(Vector{-1, 0}, "opposite")
	index.Add(Vector{1, 0}, "aligned")
	for _, k := range []int{-1, 0} {
		query := Vector{5, 0}
		assert.Nil(t, index.Search(query, k))
		assert.Equal(t, Vector{5, 0}, query)
	}
	query := Vector{5, 0}
	results := index.Search(query, 10)
	assert.Equal(t, Vector{1, 0}, query)
	require.Len(t, results, 3)
	assert.Equal(t, "aligned", results[0].Value)
	assert.Equal(t, "diagonal", results[1].Value)
	assert.Equal(t, "opposite", results[2].Value)
	assert.InDelta(t, -1, results[2].Relevance, 0.001)
	assert.Equal(t, results[:2], index.Search(Vector{1, 0}, 2))
}

func TestCodec_String(t *testing.T) {
	const name = "test.bin"

	// Create an index
	input := NewIndex[string]()
	for i := 0; i < 10; i++ {
		input.Add(randVec(), fmt.Sprintf("item-%d", i))
	}

	// Marshal, unmarshal and compare
	assert.NoError(t, input.WriteFile(name))
	defer os.Remove(name)
	output := NewIndex[string]()
	assert.NoError(t, output.ReadFile(name))
	assert.Equal(t, input, output)
}

func TestCodec_Binary(t *testing.T) {
	const name = "test.bin"

	// Create an index
	input := NewIndex[[]byte]()
	for i := 0; i < 10; i++ {
		input.Add(randVec(), []byte(fmt.Sprintf("item-%d", i)))
	}

	// Marshal, unmarshal and compare
	assert.NoError(t, input.WriteFile(name))
	defer os.Remove(name)
	output := NewIndex[[]byte]()
	assert.NoError(t, output.ReadFile(name))
	assert.Equal(t, input, output)
}

type record struct {
	Text   string
	Vector []float32
}

func loadIndex(t testing.TB) *Index[string] {
	index := NewIndex[string]()
	require.NoError(t, index.ReadFile("dist/dataset.bin"))
	return index
}

func randVec() []float32 {
	v := make([]float32, 384)
	for i := range v {
		v[i] = rand.Float32()
	}
	return v
}
