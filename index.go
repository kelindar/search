// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package search

import (
	"math"
	"sort"

	"github.com/kelindar/floats"
)

type Vector = []float32

type entry[T any] struct {
	Vector floats.Q8
	Value  T
}

// Result represents a search result.
type Result[T any] struct {
	Relevance float64 // The relevance of the result
	Value     T       // The value of the result
}

// Index scans normalized Q8 vectors for approximate cosine similarity.
// Concurrent searches require distinct query slices and no writes.
type Index[T any] struct {
	dims int
	arr  []entry[T]
}

// NewIndex creates an empty Q8 index.
func NewIndex[T any]() *Index[T] {
	return &Index[T]{
		arr: make([]entry[T], 0, 512),
	}
}

// Len returns the number of items in the index.
func (idx *Index[T]) Len() int {
	return len(idx.arr)
}

// Add normalizes vx in place and stores a quantized copy. The caller can reuse vx.
// All indexed and query vectors must be nonzero, finite, and use the
// same embedding model and dimensions.
func (idx *Index[T]) Add(vx Vector, item T) {
	q := idx.quantize(vx)
	idx.dims = len(vx)
	idx.arr = append(idx.arr, entry[T]{
		Vector: q,
		Value:  item,
	})
}

// Search normalizes query in place and returns up to k results in descending
// approximate cosine similarity order. It does not retain query.
func (idx *Index[T]) Search(query Vector, k int) []Result[T] {
	if k <= 0 {
		return nil
	}

	q := idx.quantize(query)
	dst := make(minheap[T], 0, min(k, idx.Len()))
	for _, v := range idx.arr {
		r := float64(floats.Dot(q, v.Vector))

		// If the heap is not full, add the result, otherwise replace
		// the minimum element
		switch {
		case dst.Len() < k:
			dst.Push(Result[T]{
				Value:     v.Value,
				Relevance: r,
			})
		case r > dst[0].Relevance:
			dst.Pop()
			dst.Push(Result[T]{
				Value:     v.Value,
				Relevance: r,
			})
		}
	}

	// Sort the results by relevance
	sort.Sort(&dst)
	return dst
}

func (idx *Index[T]) quantize(v Vector) floats.Q8 {
	if len(v) == 0 || idx.dims != 0 && len(v) != idx.dims {
		panic("search: invalid vector dimensions")
	}

	// Normalize before encoding so each comparison needs only a dot product.
	norm := float32(0)
	for _, x := range v {
		norm += x * x
	}

	norm = float32(math.Sqrt(float64(norm)))
	for i := range v {
		v[i] /= norm
	}

	// Pad the last block without writing beyond the caller's slice.
	if n := padded(len(v)); n != len(v) {
		buf := make(Vector, n)
		copy(buf, v)
		v = buf
	}
	return floats.NewQ8(v)
}

func padded(n int) int {
	return (n + floats.QBlockSize - 1) &^ (floats.QBlockSize - 1)
}

// --------------------------------- Heap ---------------------------------

// minheap is a min-heap of top values, ordered by relevance.
type minheap[T any] []Result[T]

// Len, Less, Swap implement the sort.Interface.
func (h *minheap[T]) Len() int           { return len(*h) }
func (h *minheap[T]) Less(i, j int) bool { return (*h)[i].Relevance > (*h)[j].Relevance }
func (h *minheap[T]) Swap(i, j int)      { (*h)[i], (*h)[j] = (*h)[j], (*h)[i] }

// Push adds a new element to the heap.
func (h *minheap[T]) Push(x Result[T]) {
	*h = append(*h, x)
	h.up(h.Len() - 1)
}

// Pop returns the minimum element from the heap.
func (h *minheap[T]) Pop() Result[T] {
	n := h.Len() - 1
	h.Swap(0, n)
	h.down(0, n)

	// Pop the last element
	x := (*h)[n]
	*h = (*h)[:n]
	return x
}

func (h minheap[T]) up(j int) {
	for {
		i := (j - 1) / 2 // parent
		if i == j || !(h[j].Relevance < h[i].Relevance) {
			break
		}

		h[i], h[j] = h[j], h[i]
		j = i
	}
}

func (h minheap[T]) down(at, n int) bool {
	i := at
	for {
		j1 := 2*i + 1
		if j1 >= n || j1 < 0 { // j1 < 0 after int overflow
			break
		}
		j := j1 // left child
		if j2 := j1 + 1; j2 < n && (h[j2].Relevance < h[j1].Relevance) {
			j = j2 // = 2*i + 2  // right child
		}
		if h[i].Relevance < h[j].Relevance {
			break
		}

		h[i], h[j] = h[j], h[i]
		i = j
	}
	return i > at
}
