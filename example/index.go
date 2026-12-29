package main

import "github.com/kelindar/search"

func loadIndex(path string) *search.Index[string] {
	index := search.NewIndex[string]()
	if err := index.ReadFile(path); err != nil {
		panic(err)
	}
	return index
}
