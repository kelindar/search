package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"time"

	"github.com/kelindar/search/llama"
)

func main() {
	run(os.Stdin, os.Stdout)
}

func run(in io.Reader, out io.Writer) {
	m, err := llama.New("../dist/MiniLM-L6-v2.Q8_0.gguf", 0)
	if err != nil {
		panic(err)
	}

	defer m.Close()

	// Load the precomputed Q8 index.
	index := loadIndex("../dist/dataset.bin")

	r := bufio.NewReader(in)
	for {
		fmt.Fprint(out, "Enter a sentence to search (or 'exit' to quit): ")
		query, _ := r.ReadString('\n')
		query = strings.TrimSpace(query)

		switch query {
		case "exit", "quit", "q", "bye", "":
			return
		default:

			// Embed the query
			embedding, err := m.EmbedText(context.Background(), query)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				continue
			}

			// Perform the search query
			start := time.Now()
			results := index.Search(embedding, 10)

			// Print the results
			fmt.Fprintf(out, "results found (elapsed=%v) :\n", time.Since(start))
			for _, r := range results {
				switch {
				case r.Relevance >= 0.85:
					fmt.Fprintf(out, " ✅ %s (%.0f%%)\n", r.Value, math.Round(r.Relevance*100))
				case r.Relevance >= 0.5:
					fmt.Fprintf(out, " ❔ %s (%.0f%%)\n", r.Value, math.Round(r.Relevance*100))
				default:
					fmt.Fprintf(out, " ❌ %s (%.0f%%)\n", r.Value, math.Round(r.Relevance*100))
				}
			}
		}
	}
}
