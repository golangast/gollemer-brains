// Package seq2seq is the encoder-decoder transformer: it
// encodes a line of tokens, attends over them, and
// generates a reply token by token, with copy and pointer
// mechanisms for carrying words across verbatim. Training
// lives here too.
//
// Layer 2 of 4 (the model) — see the repository map in the README.
package seq2seq
