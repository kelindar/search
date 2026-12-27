// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package search

import (
	"compress/flate"
	"fmt"
	"io"
	"math"
	"os"

	"github.com/kelindar/floats"
	"github.com/kelindar/iostream"
)

const indexVersion = 2

// WriteTo writes the index to a writer.
func (b *Index[T]) WriteTo(dst io.Writer) (int64, error) {
	w := iostream.NewWriter(dst)
	i := w.Offset()

	// Write version
	if err := w.WriteUint8(indexVersion); err != nil {
		return 0, err
	}

	if err := w.WriteUvarint(uint64(b.dims)); err != nil {
		return w.Offset() - i, err
	}

	// Write the index
	err := w.WriteRange(len(b.arr), func(i int, w *iostream.Writer) error {
		if _, err := w.Write(b.arr[i].Vector.Bytes()); err != nil {
			return err
		}

		// Write the value (optional)
		switch v := any(b.arr[i].Value).(type) {
		case string:
			return w.WriteString(v)
		case []byte:
			return w.WriteBytes(v)
		default:
			return nil
		}
	})

	return w.Offset() - i, err
}

// ReadFrom replaces the index on success. Only Q8 indexes are supported.
func (b *Index[T]) ReadFrom(src io.Reader) (int64, error) {
	r := iostream.NewReader(src)
	s := r.Offset()

	// Read version
	version, err := r.ReadUint8()
	if err != nil {
		return 0, err
	}

	if version != indexVersion {
		return 0, fmt.Errorf("unsupported version: %d", version)
	}

	dims, err := r.ReadUvarint()
	if err != nil {
		return r.Offset() - s, err
	}
	length, err := r.ReadUvarint()
	if err != nil {
		return r.Offset() - s, err
	}
	if dims > math.MaxInt/4 || (dims == 0) != (length == 0) {
		return r.Offset() - s, fmt.Errorf("invalid index dimensions: %d", dims)
	}

	n := padded(int(dims))
	rows := make([]entry[T], 0, min(length, 512))
	for range length {
		row := entry[T]{Vector: floats.NewQ8(n)}
		if _, err := io.ReadFull(r, row.Vector.Bytes()); err != nil {
			return r.Offset() - s, err
		}

		// Read the value (optional)
		switch any(row.Value).(type) {
		case string:
			v, err := r.ReadString()
			if err != nil {
				return r.Offset() - s, err
			}
			row.Value = any(v).(T)

		case []byte:
			v, err := r.ReadBytes()
			if err != nil {
				return r.Offset() - s, err
			}
			row.Value = any(v).(T)
		}
		rows = append(rows, row)
	}

	b.dims, b.arr = int(dims), rows
	return r.Offset() - s, nil
}

// ---------------------------------- File ----------------------------------

// WriteFile writes the index into a flate-compressed binary file.
func (idx *Index[T]) WriteFile(filename string) error {
	file, err := os.Create(filename)
	if err != nil {
		return err
	}

	defer file.Close()
	writer, err := flate.NewWriter(file, flate.DefaultCompression)
	if err != nil {
		return err
	}

	// WriteTo the underlying writer
	if _, err = idx.WriteTo(writer); err != nil {
		writer.Close()
		return err
	}
	return writer.Close()
}

// ReadFile reads the index from a flate-compressed binary file.
func (idx *Index[T]) ReadFile(filename string) error {
	file, err := os.Open(filename)
	if err != nil {
		return err
	}

	defer file.Close()
	reader := flate.NewReader(file)
	defer reader.Close()
	_, err = idx.ReadFrom(reader)
	return err
}
