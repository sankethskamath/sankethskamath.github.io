---
title: CS336 Assignment 1 notes
summary: Building a Transformer language model from scratch. Tokenization, architecture, optimization, training and generation.
---

Notes on the material covered by Stanford CS336 (Language Modeling from Scratch), Assignment 1. These are concept notes, not a walkthrough of the graded problems: they cover what you need to understand to build a tokenizer, a decoder-only Transformer, an optimizer and a training loop using nothing but tensor primitives.

## Contents

- [1. Text as bytes](#part-1)
- [2. Tokenization](#part-2)
- [3. Language modeling basics](#part-3)
- [4. Transformer building blocks](#part-4)
- [5. The full model](#part-5)
- [6. Optimization](#part-6)
- [7. Training in practice](#part-7)
- [8. Text generation](#part-8)
- [9. What the design choices buy you](#part-9)
- [Appendix](#part-10)

## Conventions

- $B$ is batch size, $T$ is sequence length, $V$ is vocabulary size, $d$ is the model width (`d_model`), $h$ is the number of attention heads, $L$ is the number of layers.
- Vectors are treated as **column vectors** in the math ($y = Wx$), which is why a linear layer's weight has shape `(d_out, d_in)`. In code the batch-like dimensions always come first and the feature dimension comes last.
- Code is PyTorch. In the spirit of "from scratch," it uses `nn.Module`, `nn.Parameter` and tensor operations, but none of the prebuilt layers such as `nn.Linear` or `nn.MultiheadAttention`.

<a id="part-1"></a>

## 1. Text as bytes

A language model works on sequences of integers. Before any modeling happens, text has to become integers, and the first decision is what the atomic unit is. Modern tokenizers start from **bytes**, so it is worth being precise about how text becomes bytes.

### 1.1 Unicode code points and encodings

**Unicode** is a standard that assigns an integer, called a *code point*, to every character: letters, digits, CJK ideographs, emoji, control characters. There are well over 150,000 assigned characters, and the code space runs from `U+0000` to `U+10FFFF` (about 1.1 million possible values).

In Python, `ord` and `chr` convert between a one-character string and its code point:

```python
>>> ord("牛")
29275
>>> chr(29275)
'牛'
>>> hex(ord("牛"))
'0x725b'
```

A Python `str` is a sequence of code points. A code point is an abstract number. It says nothing about how the character is stored on disk or sent over a network. That is the job of an **encoding**, a rule for turning code points into bytes.

Two things are easy to confuse:

- **Character set** (Unicode): which integer stands for which character.
- **Encoding** (UTF-8, UTF-16, UTF-32): how each integer is laid out as bytes.

A side note on `chr(0)`: it is the null character. Its `repr` is `'\x00'`, but printing it shows nothing visible. The difference between `repr(s)` (an unambiguous representation) and `print(s)` (the rendered text) matters whenever you debug tokenizers, because whitespace and control characters look identical or invisible when printed.

### 1.2 UTF-8 in detail

UTF-8 is a variable-length encoding: each code point becomes one to four bytes.

| Code point range | Bytes | Bit layout |
|---|---|---|
| `U+0000` to `U+007F` | 1 | `0xxxxxxx` |
| `U+0080` to `U+07FF` | 2 | `110xxxxx 10xxxxxx` |
| `U+0800` to `U+FFFF` | 3 | `1110xxxx 10xxxxxx 10xxxxxx` |
| `U+10000` to `U+10FFFF` | 4 | `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` |

The `x` bits hold the code point, most significant bits first. Worked example for 牛 (`U+725B`):

```
0x725B           = 0111 0010 0101 1011          (16 bits, so 3-byte form)
split 4 / 6 / 6  = 0111 | 001001 | 011011
add prefixes     = 1110 0111 | 10 001001 | 10 011011
bytes            = E7 89 9B
```

```python
>>> "牛".encode("utf-8")
b'\xe7\x89\x9b'
>>> list("hello! こんにちは!".encode("utf-8"))   # 7 + 5*3 + 1 = 23 bytes
[104, 101, 108, 108, 111, 33, 32, 227, 129, 147, ...]
```

Properties that fall out of this design:

- **ASCII compatible.** Any ASCII text is already valid UTF-8, one byte per character.
- **Self-synchronizing.** A byte starting with `10` is always a continuation byte, and a byte starting with `0`, `110`, `1110` or `11110` always starts a character. You can jump into the middle of a stream and find the next character boundary.
- **Not every byte sequence is valid.** A lead byte must be followed by the right number of continuation bytes. The bytes `0xC0`, `0xC1` and `0xF5` to `0xFF` never appear at all.

#### Why UTF-8 and not UTF-16 or UTF-32

| | UTF-8 | UTF-16 | UTF-32 |
|---|---|---|---|
| Bytes per code point | 1 to 4 | 2 or 4 | 4 |
| `"hello"` | 5 bytes | 10 bytes | 20 bytes |
| ASCII compatible | yes | no | no |
| Byte-order issues | none | needs BOM or fixed endianness | same |

For tokenization the argument is mostly about sequence length and wasted modeling capacity. UTF-16 and UTF-32 pad common characters with zero bytes, so a byte-level model would spend much of its sequence on bytes that carry no information. UTF-8 is also the dominant encoding of text on the web, so training data is almost always UTF-8 already.

#### Why bytes at all

If we tokenized on code points, the base vocabulary would have 150,000+ entries, most of them extremely rare, and any character not seen in training would be out of vocabulary. With bytes:

- The base vocabulary has exactly **256** entries.
- **Any** string, in any language, including text never seen in training, can be represented. There is no out-of-vocabulary problem.

The cost is length: a byte sequence is longer than the character sequence, and much longer than a word sequence. Chapter 2 fixes that with byte-pair encoding, which merges frequent byte sequences into single tokens.

### 1.3 What goes wrong when you decode carelessly

**Decoding byte by byte is wrong.** This function looks reasonable and works on ASCII:

```python
def decode_wrong(bs: bytes) -> str:
    return "".join(bytes([b]).decode("utf-8") for b in bs)

decode_wrong("hello".encode("utf-8"))   # 'hello'
decode_wrong("牛".encode("utf-8"))      # UnicodeDecodeError
```

It fails on any multi-byte character, because `0xE7` alone is a lead byte with no continuation bytes. Characters are encoded as *groups* of bytes, and only the whole group decodes. The right approach is to concatenate all bytes first and decode once.

**Not every byte sequence decodes.** For example `b"\xc3\x28"` is invalid: `0xC3` announces a two-byte character, but `0x28` is not a continuation byte. Similarly `b"\xe7\x89"` is a truncated three-byte character.

This matters for language models because **token boundaries need not align with character boundaries**. A BPE vocabulary contains arbitrary byte strings, and a model can generate a sequence of token IDs whose concatenated bytes are not valid UTF-8 (say, the first two bytes of 牛 followed by an ASCII letter). A decoder for model output therefore needs to be tolerant:

```python
b"\xe7\x89".decode("utf-8", errors="replace")   # '�'  (the replacement character)
```

With `errors="replace"`, malformed bytes become `U+FFFD` (�) and decoding never raises. The same issue shows up when streaming generated text token by token: you may have to hold back bytes until a character is complete.

### Summary

- Unicode maps characters to integers. UTF-8 maps those integers to one to four bytes.
- Tokenizers start from UTF-8 bytes: a 256-entry base vocabulary that covers all text.
- Bytes only decode in complete groups. Concatenate before decoding, and decode model output with `errors="replace"`.

<a id="part-2"></a>

## 2. Tokenization

A tokenizer maps a string to a list of integer IDs and back. The choice of tokenizer fixes the vocabulary size $V$ (which sets the size of the embedding and output layers) and the sequence length for a given text (which sets the cost of everything else).

### 2.1 The design space

| Unit | Vocabulary | Sequence length | Unknown words |
|---|---|---|---|
| Words | huge (100k to millions) | short | common: anything unseen is `<unk>` |
| Characters / code points | 150k+ possible, long tail | long | rare characters still unseen |
| Bytes | 256 | longest | none |
| Subwords (BPE, WordPiece, Unigram) | chosen, typically 10k to 200k | medium | none if byte-based |

**Word-level** tokenization gives short sequences but cannot represent words it has not seen, handles morphology poorly ("run", "running", "runs" are unrelated IDs), and requires language-specific rules about what a word is.

**Byte-level** tokenization has no unknowns but produces long sequences. Long sequences are expensive because self-attention costs $O(T^2)$, and they make the modeling problem harder: the model has to learn spelling before it can learn anything else, and dependencies stretch across many more positions.

**Subword** tokenization sits between the two. Frequent words become single tokens, rare words are spelled out from pieces, and with a byte-level base nothing is ever out of vocabulary. Byte-pair encoding is the most common way to build such a vocabulary.

### 2.2 Byte-pair encoding: the training algorithm

BPE began as a data compression algorithm (Gage, 1994): repeatedly replace the most frequent pair of adjacent symbols with a new symbol. Sennrich et al. (2016) applied it to build subword vocabularies for machine translation, and GPT-2 applied it to raw bytes.

Training a byte-level BPE tokenizer takes a corpus, a target vocabulary size and a list of special tokens, and produces:

- `vocab`: a mapping from token ID to `bytes`
- `merges`: an ordered list of pairs `(bytes, bytes)`, in the order they were created

The procedure:

1. **Initialize the vocabulary** with the 256 single-byte values, plus any special tokens.
2. **Pre-tokenize** the corpus into coarse chunks (roughly words) and count how often each distinct chunk occurs. Represent each chunk as a sequence of single bytes.
3. **Count** every adjacent pair of tokens within chunks, weighted by chunk frequency.
4. **Merge** the most frequent pair $(A, B)$: add the new token $AB$ to the vocabulary, record the merge, and replace every occurrence of $A$ followed by $B$ with $AB$.
5. Repeat steps 3 and 4 until the vocabulary reaches the target size.

**Tie-breaking.** When several pairs share the highest count, a deterministic rule is needed so that training is reproducible. The CS336 convention is to pick the lexicographically greatest pair, comparing the pairs as tuples of `bytes`. In Python, `max(pairs, key=lambda p: (count[p], p))` does exactly this.

#### A worked example

Take this corpus and split it on whitespace:

```
low low low low low lower lower widest widest widest newest newest newest newest newest newest
```

Word counts: `low: 5, lower: 2, widest: 3, newest: 6`. Each word starts as a sequence of bytes, for example `(l, o, w)`.

Initial pair counts:

| Pair | Count | From |
|---|---|---|
| `e s` | 9 | widest (3) + newest (6) |
| `s t` | 9 | widest (3) + newest (6) |
| `w e` | 8 | lower (2) + newest (6) |
| `l o` | 7 | low (5) + lower (2) |
| `o w` | 7 | low (5) + lower (2) |
| `n e` | 6 | newest |
| `e w` | 6 | newest |
| `w i`, `i d`, `d e` | 3 | widest |
| `e r` | 2 | lower |

- **Merge 1.** `e s` and `s t` tie at 9. `('s','t')` is lexicographically greater than `('e','s')`, so merge **`s t` → `st`**. Now `widest = (w, i, d, e, st)` and `newest = (n, e, w, e, st)`.
- **Merge 2.** The pair `(e, st)` now has count 9, the maximum. Merge **`e st` → `est`**. Note that `w e` dropped from 8 to 2, because the `e` in "newest" was absorbed.
- **Merge 3.** `l o` and `o w` tie at 7. Pick the greater: **`o w` → `ow`**.
- **Merge 4.** `(l, ow)` has count 7: **`l ow` → `low`**.
- **Merge 5.** `(n, e)`, `(e, w)` and `(w, est)` tie at 6. The greatest is **`w est` → `west`**.
- **Merge 6.** `(n, e)` and `(e, west)` tie at 6: **`n e` → `ne`**.

After six merges the words are `(low)`, `(low, e, r)`, `(w, i, d, est)`, `(ne, west)`. Frequent words collapse into one or two tokens. Rare ones stay spelled out.

Two observations from the example:

- Merge counts must be **updated** after every merge. Pairs that overlapped the merged pair lose count, and new pairs involving the new token appear.
- Merges build on each other: `est` is built from `st`, and `west` from `est`.

#### A minimal implementation

This version is correct but slow. It recounts all pairs on every iteration.

```python
import regex as re
from collections import Counter

# GPT-2's pre-tokenization pattern
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def train_bpe(text: str, vocab_size: int, special_tokens: list[str]):
    vocab = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")

    # Split on special tokens so nothing merges across them, then pre-tokenize.
    if special_tokens:
        split_pat = "|".join(re.escape(t) for t in special_tokens)
        pieces = re.split(split_pat, text)
    else:
        pieces = [text]

    words = Counter()   # tuple of bytes objects -> frequency
    for piece in pieces:
        for m in re.finditer(PAT, piece):
            words[tuple(bytes([b]) for b in m.group().encode("utf-8"))] += 1

    merges = []
    while len(vocab) < vocab_size:
        pairs = Counter()
        for word, n in words.items():
            for a, b in zip(word, word[1:]):
                pairs[(a, b)] += n
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))   # count, then lexicographic
        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]

        new_words = Counter()
        for word, n in words.items():
            out, i = [], 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best:
                    out.append(word[i] + word[i + 1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            new_words[tuple(out)] += n
        words = new_words
    return vocab, merges
```

### 2.3 Pre-tokenization and special tokens

#### Why pre-tokenize

Naively, every merge requires a pass over the entire corpus to count pairs. Pre-tokenization avoids this:

- **Efficiency.** Split the corpus into chunks once and count the *distinct* chunks. If "the" occurs ten million times, its internal pairs are counted once and multiplied by ten million. The merge loop then runs over the table of distinct pre-tokens (hundreds of thousands of entries) and never touches the raw corpus again.
- **Sensible boundaries.** Pairs are only counted *within* a pre-token, so no token ever spans two pre-tokens. This stops the vocabulary from filling with tokens that glue the end of one word to the start of the next.

The simplest pre-tokenizer is `text.split()`. GPT-2 uses the regex shown above, which is applied with the third-party `regex` module because it needs Unicode classes such as `\p{L}`. In words, it matches, in order of preference:

1. common English contractions (`'s`, `'t`, `'ll`, `'ve`, `'re`, ...)
2. an optional leading space followed by letters
3. an optional leading space followed by digits
4. an optional leading space followed by other non-space symbols
5. runs of whitespace

The leading space is kept attached to the word. This means `" the"` and `"the"` are different pre-tokens, and it makes tokenization lossless: concatenating the pre-tokens reproduces the input exactly, so no separate rule is needed to restore spaces when decoding.

```python
>>> re.findall(PAT, "some text that i'll pre-tokenize")
['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
```

Use `re.finditer` on a large corpus so the matches are not all held in memory at once.

#### Special tokens

Special tokens are strings such as `<|endoftext|>` that carry structural meaning: document boundaries, padding, chat roles. They need different treatment from ordinary text:

- They are **added to the vocabulary directly** and get a fixed ID. They are never split and never take part in merges.
- **During training**, split the corpus on special tokens *before* pre-tokenizing, and drop them. Otherwise the regex would break `<|endoftext|>` into pieces like `<|`, `endoftext`, `|>`, and merges could form across document boundaries.
- **During encoding**, split the input on special tokens while *keeping* them (a capturing group in `re.split`), emit the special token's ID directly, and run BPE on the text in between.

Two practical details:

- Use `re.escape` on special tokens, because `|` is a regex metacharacter.
- If special tokens can overlap (say `<|endoftext|>` and `<|endoftext|><|endoftext|>`), sort them by length, longest first, so the longest match wins.

The `<|endoftext|>` token also matters at generation time: the model learns to emit it at the end of a document, which gives the sampling loop a natural stopping condition.

### 2.4 Encoding and decoding with a trained vocabulary

#### Encoding

Given `vocab` and `merges`:

1. Split the text on special tokens, keeping them.
2. Pre-tokenize each ordinary segment with the same regex used in training.
3. For each pre-token, start from its individual bytes and **apply the merges in the order they were learned**.
4. Look up each resulting byte string's ID.

Order matters. The merge `(e, st)` can only apply after `(s, t)` has created `st`. A clean way to implement step 3 is to give each merge a rank (its index in `merges`) and repeatedly apply the lowest-ranked merge present in the word:

```python
def encode_word(word: bytes, rank: dict[tuple[bytes, bytes], int]) -> list[bytes]:
    parts = [bytes([b]) for b in word]
    while len(parts) > 1:
        best = min(zip(parts, parts[1:]), key=lambda p: rank.get(p, float("inf")))
        if best not in rank:
            break                       # no applicable merges left
        out, i = [], 0
        while i < len(parts):
            if i + 1 < len(parts) and (parts[i], parts[i + 1]) == best:
                out.append(parts[i] + parts[i + 1])
                i += 2
            else:
                out.append(parts[i])
                i += 1
        parts = out
    return parts
```

Because each pre-token is encoded independently, results can be cached per distinct pre-token. Natural text is highly repetitive, so a cache gives a large speedup.

#### Decoding

Decoding is simpler: look up each ID's bytes, concatenate everything, then decode once.

```python
def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
```

Concatenate first, because a single character's bytes may be spread over several tokens. Use `errors="replace"`, because a model can produce ID sequences whose bytes are not valid UTF-8 (see chapter 1).

For valid input text, `decode(encode(s)) == s` always holds. This round-trip property is the first test to write for any tokenizer.

### 2.5 Making BPE fast

The minimal implementation above takes far too long on a multi-gigabyte corpus. Three things make it practical.

#### Parallel pre-tokenization

Pre-tokenization is a pure function of a chunk of text, and the regex pass is usually the dominant cost. Split the file into chunks, run the regex in worker processes, and sum the resulting counters.

The catch is that a chunk boundary must not fall in the middle of a pre-token or a document. The standard trick is to pick tentative boundaries at even byte offsets and then move each one forward to the next occurrence of the special token `<|endoftext|>`. Since training splits on that token anyway, cutting there cannot change the result.

Use `multiprocessing` (processes, not threads, because of the GIL), and have each worker open the file and read only its own byte range.

#### Incremental pair counts

After a merge of $(A, B)$, the only counts that change are those of pairs that touched an occurrence of $AB$. For a word `(..., X, A, B, Y, ...)` with frequency $n$:

- `(X, A)` and `(B, Y)` lose $n$
- `(X, AB)` and `(AB, Y)` gain $n$
- `(A, B)` is removed

So keep two structures across iterations:

- `pair_counts`: pair → total count
- `pair_to_words`: pair → the set of words that contain it

On each merge, look up only the words containing the best pair, update those words, and adjust the counts for the affected neighbors. Everything else is untouched. This turns each merge from a pass over the whole table into work proportional to the number of affected words.

Finding the maximum can stay a linear scan over `pair_counts` (often fast enough) or use a heap with lazy deletion.

#### Profile before optimizing

Use `cProfile`, `py-spy` or `scalene` to find where time goes. The usual finding is that pre-tokenization dominates until it is parallelized, after which the merge loop dominates until pair counts are made incremental. Debug on a small subset of the data, such as the validation file, before running on the full training set.

#### Streaming encoding

Encoding a multi-gigabyte file should not load it into memory. An `encode_iterable` function takes an iterable of strings (for example an open file handle, which yields lines) and lazily yields token IDs:

```python
def encode_iterable(self, iterable):
    for chunk in iterable:
        yield from self.encode(chunk)
```

Chunking by lines is safe as long as no token can span a chunk boundary. Line-based chunks satisfy this for the GPT-2 pattern in most cases, but a special token split across two chunks would be missed, so chunk boundaries deserve the same care as in training.

#### Storing the result

Once a dataset is tokenized, store the IDs as a flat NumPy array. With $V \le 65{,}536$, `uint16` is enough and halves the size compared with `int32`. Chapter 7 covers loading this array lazily with `np.memmap`.

### 2.6 Vocabulary size and compression ratio

The **compression ratio** of a tokenizer on some text is bytes per token:

$$\text{compression ratio} = \frac{\text{number of UTF-8 bytes}}{\text{number of tokens}}$$

A byte-level tokenizer scores exactly 1. BPE vocabularies in the tens of thousands, trained on English, typically land around 3 to 4.5 bytes per token on in-domain text.

What changes with vocabulary size:

- **Larger $V$**: shorter sequences (more context fits in a fixed window, less compute per byte), but bigger embedding and output matrices ($2Vd$ parameters without weight tying), a more expensive softmax, and more rare tokens that receive few gradient updates.
- **Smaller $V$**: the reverse. Longer sequences, smaller tables, every token well trained.

Other things to keep in mind:

- **Domain mismatch.** A tokenizer trained on one corpus compresses another corpus worse. A vocabulary learned from simple children's stories will split much of general web text into many small pieces.
- **Throughput.** Measure encoding speed in bytes per second. It tells you how long tokenizing a large corpus will take, and it is often the bottleneck in data preparation.
- **Losses are not comparable across tokenizers.** Per-token cross-entropy depends on what a token is. Compare models with different tokenizers in bits per byte (chapter 3).
- **Longest tokens are informative.** Looking at the longest entries in a trained vocabulary is a quick sanity check: they should be recognizable frequent words or phrases from the corpus, usually with a leading space.

### Summary

- BPE starts from 256 bytes and greedily merges the most frequent adjacent pair until the vocabulary reaches the target size.
- Pre-tokenization makes training tractable and keeps tokens within word boundaries. Special tokens bypass BPE entirely.
- Encoding replays merges in learned order. Decoding concatenates bytes and decodes once, tolerantly.
- Speed comes from parallel pre-tokenization, incremental pair counts, and caching.

<a id="part-3"></a>

## 3. Language modeling basics

### 3.1 Autoregressive factorization

A language model assigns a probability to a sequence of tokens $x_1, \dots, x_T$. By the chain rule of probability, any joint distribution factors exactly as

$$p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}).$$

No approximation is involved. The modeling problem reduces to one task: **given a prefix, predict a distribution over the next token**. A model $p_\theta$ that does this can

- **score** text, by multiplying the conditional probabilities, and
- **generate** text, by sampling one token at a time and appending it to the prefix (chapter 8).

Training is maximum likelihood: choose $\theta$ to maximize the probability of the training corpus, or equivalently minimize the average negative log-probability of each token given its prefix.

### 3.2 From token IDs to logits

A Transformer LM is a function with this signature:

| Stage | Shape | Type |
|---|---|---|
| Input token IDs | $(B, T)$ | integers in $[0, V)$ |
| After embedding | $(B, T, d)$ | floats |
| After $L$ Transformer blocks | $(B, T, d)$ | floats |
| Output logits | $(B, T, V)$ | floats |

The output at position $t$ is a vector of $V$ **logits**, unnormalized scores. Applying softmax turns them into the model's distribution over the token at position $t+1$:

$$p_\theta(x_{t+1} = v \mid x_{1:t}) = \text{softmax}(o_t)_v = \frac{\exp(o_{t,v})}{\sum_{u} \exp(o_{t,u})}.$$

#### One sequence, $T$ training examples

A sequence of $T+1$ tokens gives $T$ prediction problems: predict $x_2$ from $x_1$, $x_3$ from $x_{1:2}$, and so on. The Transformer computes all $T$ predictions **in a single forward pass**:

```
tokens:   the  cat  sat  on   the  mat
inputs:   the  cat  sat  on   the          x = tokens[:-1]
targets:  cat  sat  on   the  mat          y = tokens[1:]
```

The output at position $t$ is trained to predict the input at position $t+1$. This only works if position $t$ cannot see positions after $t$, since otherwise the model would just copy the answer. The **causal mask** in self-attention (chapter 4) enforces this. Feeding the true previous tokens as input during training, not the model's own samples, is called *teacher forcing*.

### 3.3 Cross-entropy and perplexity

#### The loss

The training loss is the average negative log-likelihood of the correct next token, over all positions and all sequences in the batch:

$$\ell(\theta) = -\frac{1}{BT} \sum_{b=1}^{B} \sum_{t=1}^{T} \log p_\theta\big(x^{(b)}_{t+1} \mid x^{(b)}_{1:t}\big).$$

This is the **cross-entropy** between the empirical next-token distribution (a one-hot vector on the true token) and the model's predicted distribution.

#### Computing it stably

For one position with logits $o \in \mathbb{R}^V$ and target $y$:

$$-\log \text{softmax}(o)_y = -o_y + \log \sum_{u} \exp(o_u).$$

Computing softmax first and then taking the log is numerically unsafe: `exp` overflows for large logits and the log of an underflowed probability is `-inf`. Two fixes, used together:

1. **Subtract the maximum logit.** Softmax is invariant to adding a constant to all logits, so replace $o$ with $o - \max_u o_u$. Now the largest exponent is $\exp(0) = 1$ and nothing overflows.
2. **Cancel the log and the exp analytically**, as in the formula above, so that you never form the probability and then take its log.

```python
def cross_entropy(logits, targets):
    # logits: (..., V) floats, targets: (...) integer class indices
    logits = logits - logits.max(dim=-1, keepdim=True).values
    log_z = torch.log(torch.exp(logits).sum(dim=-1))
    target_logits = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (log_z - target_logits).mean()
```

`torch.logsumexp` does the same job as the first two lines in one stable call.

#### Sanity checks on the loss value

- **At initialization** the model knows nothing, so its predictions should be close to uniform, giving a loss near $\ln V$. For $V = 10{,}000$ that is $\ln 10{,}000 \approx 9.21$. For $V = 50{,}257$ it is about $10.82$. An initial loss far from this points to a bug in the model or the initialization.
- **A unigram model** (always predicting token frequencies) is the next baseline. A model that does not beat it has learned nothing from context.
- **Zero** is the lower bound, reached only by assigning probability 1 to every correct token. Natural language has irreducible uncertainty, so real losses plateau well above zero.

#### Perplexity

Perplexity is the exponential of the average cross-entropy:

$$\text{perplexity} = \exp\!\Big(\frac{1}{m} \sum_{i=1}^{m} \ell_i\Big).$$

Interpretation: the model is, on average, as uncertain as if it were choosing uniformly among *perplexity* tokens. A uniform model has perplexity $V$. A loss of 1.5 nats corresponds to perplexity $e^{1.5} \approx 4.5$.

Perplexity is the same information as the loss on a different scale. It is common for reporting. The loss itself is what you optimize and what you plot.

#### Units, and comparing across tokenizers

- Loss computed with the natural log is in **nats** per token. Divide by $\ln 2$ to get **bits** per token.
- Per-token numbers depend on the tokenizer: a model with bigger tokens faces a harder prediction per token but makes fewer predictions. To compare models with different tokenizers, normalize by the amount of text:

$$\text{bits per byte} = \frac{\text{loss in nats per token}}{\ln 2 \times \text{bytes per token}}.$$

- There is a direct link to compression: a model with cross-entropy $H$ bits per token can, paired with an arithmetic coder, compress text to about $H$ bits per token. A better language model is a better compressor.

### Summary

- Language modeling is next-token prediction, justified exactly by the chain rule.
- The model maps $(B, T)$ token IDs to $(B, T, V)$ logits, and one forward pass trains all $T$ positions at once thanks to causal masking.
- The loss is mean cross-entropy, computed with the log-sum-exp trick. Expect about $\ln V$ at initialization.
- Perplexity is $\exp(\text{loss})$. Use bits per byte to compare across tokenizers.

<a id="part-4"></a>

## 4. Transformer building blocks

This chapter builds every component of a modern decoder-only Transformer from tensor primitives. Chapter 5 assembles them.

All modules operate on the **last dimension** and treat every leading dimension as a batch dimension. Writing them this way means the same code works for inputs shaped `(d,)`, `(T, d)`, `(B, T, d)` or `(B, h, T, d)`.

```python
import math
import torch
import torch.nn as nn
from einops import rearrange
```

### 4.1 Linear layers, embeddings and initialization

#### Linear

A linear layer computes $y = Wx$ with $W \in \mathbb{R}^{d_\text{out} \times d_\text{in}}$. Modern LLMs usually **drop the bias** term. The layers are surrounded by normalization and residual connections, the bias adds little, and removing it slightly simplifies the model.

```python
class Linear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        std = math.sqrt(2.0 / (d_in + d_out))
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x):
        return torch.einsum("...i,oi->...o", x, self.weight)
```

The weight is stored as `(d_out, d_in)` to match the column-vector convention $y = Wx$. The einsum string makes the batching explicit: any leading dimensions, contract over `i`.

#### Embedding

An embedding layer is a lookup table $E \in \mathbb{R}^{V \times d}$. Token ID $i$ maps to row $i$. It is equivalent to multiplying a one-hot vector by $E$, implemented as indexing.

```python
class Embedding(nn.Module):
    def __init__(self, num_embeddings, d_model):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, d_model))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids):          # (...,) ints -> (..., d_model)
        return self.weight[token_ids]
```

#### Why initialization matters

If weights are too large, activations and gradients grow with depth until they overflow. If too small, they shrink to nothing. The goal is to keep the variance of activations roughly constant from layer to layer, in both the forward and the backward pass.

For $y = Wx$ with independent zero-mean weights of variance $\sigma^2$:

$$\text{Var}(y_j) = d_\text{in}\, \sigma^2\, \text{Var}(x_i).$$

Preserving forward variance needs $\sigma^2 = 1/d_\text{in}$. Preserving backward (gradient) variance needs $\sigma^2 = 1/d_\text{out}$. **Glorot (Xavier) initialization** compromises:

$$\sigma^2 = \frac{2}{d_\text{in} + d_\text{out}}.$$

The scheme used in these notes:

| Parameter | Initialization |
|---|---|
| Linear weights | $\mathcal{N}\big(0, \frac{2}{d_\text{in}+d_\text{out}}\big)$, truncated at $\pm 3\sigma$ |
| Embeddings | $\mathcal{N}(0, 1)$, truncated at $\pm 3$ |
| RMSNorm gains | 1 |

Truncation removes extreme outliers that would otherwise appear somewhere among millions of samples. Pre-norm and residual connections make Transformers fairly forgiving of initialization, but a bad scale still shows up as a wrong initial loss or early instability.

### 4.2 Normalization

#### LayerNorm and RMSNorm

Normalization layers keep activations at a predictable scale, which stabilizes training in deep networks.

**LayerNorm** (Ba et al., 2016) normalizes each activation vector $a \in \mathbb{R}^d$ to zero mean and unit variance, then applies a learned gain and bias:

$$\text{LayerNorm}(a) = \frac{a - \mu(a)}{\sqrt{\sigma^2(a) + \epsilon}} \odot g + b.$$

**RMSNorm** (Zhang and Sennrich, 2019) drops the mean subtraction and the bias. It only rescales:

$$\text{RMSNorm}(a)_i = \frac{a_i}{\text{RMS}(a)}\, g_i, \qquad \text{RMS}(a) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} a_i^2 + \epsilon}.$$

The empirical finding behind RMSNorm is that re-scaling is what matters and re-centering does not, so the cheaper operation works as well. It is the norm used in LLaMA-style models.

```python
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        in_dtype = x.dtype
        x = x.to(torch.float32)            # squaring can overflow in half precision
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms * self.weight).to(in_dtype)
```

Normalization is applied independently at every position: the statistics are computed over the $d$ features of one token, never across the batch or across time. That is what distinguishes it from BatchNorm, and why it behaves identically in training and inference.

#### Pre-norm versus post-norm

The original Transformer applies normalization **after** each residual addition (post-norm):

$$x \leftarrow \text{Norm}(x + \text{Sublayer}(x)).$$

Modern models normalize the **input** of each sublayer (pre-norm):

$$x \leftarrow x + \text{Sublayer}(\text{Norm}(x)).$$

The difference is the residual path. In pre-norm, there is an uninterrupted identity path from the input embeddings to the final output, with sublayers adding to it. Gradients flow through that path without passing through any normalization, which makes deep stacks much easier to train and less dependent on learning-rate warmup. In post-norm, every layer's normalization sits on the main path.

One consequence: with pre-norm, the output of the last block is never normalized, so a **final norm** is added before the output projection.

### 4.3 Feed-forward networks

Each Transformer block contains a position-wise feed-forward network (FFN): a small MLP applied to every position independently. Attention moves information between positions. The FFN transforms the information at each position.

#### From ReLU to SwiGLU

The original Transformer's FFN:

$$\text{FFN}(x) = W_2\, \text{ReLU}(W_1 x), \qquad W_1 \in \mathbb{R}^{d_\text{ff} \times d},\; W_2 \in \mathbb{R}^{d \times d_\text{ff}},\; d_\text{ff} = 4d.$$

Two changes lead to the modern form.

**A smoother activation.** SiLU (also called Swish):

$$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}.$$

It behaves like ReLU for large $|x|$, but is smooth at zero and slightly non-monotonic, with a small negative dip, so gradients do not vanish for negative inputs.

**Gating.** A gated linear unit (Dauphin et al., 2017) multiplies one linear projection by a squashed version of another:

$$\text{GLU}(x) = \sigma(W_1 x) \odot W_2 x.$$

One branch decides, per feature, how much of the other branch passes through.

**SwiGLU** (Shazeer, 2020) combines them, using SiLU as the gate's nonlinearity:

$$\text{FFN}(x) = W_2\big(\text{SiLU}(W_1 x) \odot W_3 x\big),$$

with $W_1, W_3 \in \mathbb{R}^{d_\text{ff} \times d}$ and $W_2 \in \mathbb{R}^{d \times d_\text{ff}}$.

#### The 8/3 sizing

SwiGLU has three weight matrices where the ReLU FFN has two. To keep the parameter count equal:

$$\underbrace{3 \cdot d \cdot d_\text{ff}}_{\text{SwiGLU}} = \underbrace{2 \cdot d \cdot 4d}_{\text{ReLU FFN}} \;\Longrightarrow\; d_\text{ff} = \tfrac{8}{3} d.$$

In practice $d_\text{ff}$ is rounded to a multiple of 64 for hardware efficiency. For example, $d = 512$ gives $\frac{8}{3} \cdot 512 \approx 1365$, rounded to 1344.

```python
def silu(x):
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def forward(self, x):
        return self.w2(silu(self.w1(x)) * self.w3(x))
```

The evidence for SwiGLU is empirical. It gave small, consistent gains in Shazeer's comparison of FFN variants, with no theoretical account offered for why, and it was then adopted widely.

### 4.4 Softmax

Softmax turns a vector of scores into a probability distribution:

$$\text{softmax}(v)_i = \frac{\exp(v_i)}{\sum_j \exp(v_j)}.$$

As in chapter 3, subtract the maximum before exponentiating. The result is mathematically identical and cannot overflow.

```python
def softmax(x, dim):
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)
```

### 4.5 Scaled dot-product attention

Attention lets each position gather information from other positions. Each position emits a **query** ("what am I looking for"), a **key** ("what do I contain") and a **value** ("what I will hand over if selected"). For queries $Q \in \mathbb{R}^{n \times d_k}$, keys $K \in \mathbb{R}^{m \times d_k}$ and values $V \in \mathbb{R}^{m \times d_v}$:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V.$$

Step by step:

1. $QK^\top \in \mathbb{R}^{n \times m}$: the dot product of every query with every key, a similarity score.
2. Divide by $\sqrt{d_k}$.
3. Softmax over each row: each query gets a distribution over the $m$ keys.
4. Multiply by $V$: each output is a weighted average of the value vectors.

#### Why divide by $\sqrt{d_k}$

If the components of $q$ and $k$ are independent with zero mean and unit variance, then $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$, so its typical magnitude is $\sqrt{d_k}$. Without scaling, larger $d_k$ means larger logits, softmax saturates toward a one-hot output, and the gradient through it becomes tiny. Dividing by $\sqrt{d_k}$ keeps the logits at unit scale regardless of dimension.

#### Masking

A boolean mask of shape $(n, m)$ says which keys each query may attend to. Disallowed positions get a score of $-\infty$ **before** the softmax, so they receive weight exactly zero and the remaining weights still sum to one.

```python
def scaled_dot_product_attention(q, k, v, mask=None):
    # q: (..., n, d_k)   k: (..., m, d_k)   v: (..., m, d_v)   mask: (..., n, m), True = may attend
    d_k = q.shape[-1]
    scores = torch.einsum("...nd,...md->...nm", q, k) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.einsum("...nm,...mv->...nv", softmax(scores, dim=-1), v)
```

### 4.6 Causal masking

For language modeling, position $i$ may attend only to positions $j \le i$. The mask is lower triangular:

```
          keys →
          0  1  2  3
query 0   ✓  ·  ·  ·
query 1   ✓  ✓  ·  ·
query 2   ✓  ✓  ✓  ·
query 3   ✓  ✓  ✓  ✓
```

```python
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
```

This is what makes parallel training possible. With the mask, the output at position $t$ depends only on tokens $1..t$, so a single forward pass over a length-$T$ sequence produces $T$ valid next-token predictions with no information leaking from the future. It also makes training consistent with generation, where future tokens do not exist yet.

A useful test: change a token at position $j$ and check that outputs at positions before $j$ are unchanged.

### 4.7 Multi-head self-attention

One attention operation gives each position a single distribution over the others. **Multi-head** attention runs $h$ attention operations in parallel, each in its own lower-dimensional subspace, so different heads can attend to different things (syntax, coreference, the previous token, and so on).

In **self**-attention, queries, keys and values all come from the same sequence $x \in \mathbb{R}^{T \times d}$:

$$\text{MultiHead}(x) = W_O \,\big[\text{head}_1; \dots; \text{head}_h\big], \qquad \text{head}_i = \text{Attention}(Q_i, K_i, V_i).$$

With $d_k = d_v = d/h$, the per-head projections can be stored as single $d \times d$ matrices $W_Q, W_K, W_V$ whose outputs are split into $h$ chunks. The total cost is about the same as one full-width head.

Implementation recipe:

1. Project: `q, k, v = W_Q x, W_K x, W_V x`, each `(B, T, d)`.
2. Split heads: reshape to `(B, h, T, d/h)`. The head dimension is now a batch dimension.
3. Apply RoPE to `q` and `k` (section 4.9).
4. Run scaled dot-product attention with the causal mask. All heads run in one batched call.
5. Merge heads: reshape back to `(B, T, d)`.
6. Apply the output projection $W_O$.

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, rope=None):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
        self.rope = rope

    def forward(self, x):                                   # x: (..., T, d_model)
        T = x.shape[-2]
        split = lambda t: rearrange(t, "... t (h d) -> ... h t d", h=self.num_heads)
        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        if self.rope is not None:
            pos = torch.arange(T, device=x.device)
            q, k = self.rope(q, pos), self.rope(k, pos)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(q, k, v, mask)   # (..., h, T, d/h)
        return self.output_proj(rearrange(out, "... h t d -> ... t (h d)"))
```

### 4.8 Position information

Self-attention has no built-in notion of order. Without the causal mask it is **permutation-equivariant**: shuffle the input tokens and the outputs shuffle the same way. "Dog bites man" and "man bites dog" would be indistinguishable. Position information has to be injected somehow.

| Scheme | How it works | Used in |
|---|---|---|
| Sinusoidal absolute | Add fixed sin/cos vectors of different frequencies to the token embeddings | Original Transformer |
| Learned absolute | Add a learned vector per position index | GPT-2, BERT |
| Relative position bias | Add a learned bias to attention scores based on the offset $i - j$ | T5 |
| ALiBi | Subtract a fixed penalty proportional to distance from attention scores | some long-context models |
| RoPE | Rotate queries and keys by an angle proportional to position | LLaMA and most recent LLMs |

Absolute schemes tie the model to specific position indices: a learned table cannot represent positions beyond its length, and what matters linguistically is usually the *relative* offset between tokens, which the model has to learn indirectly. Relative schemes encode the offset directly in the attention computation.

A subtlety: a **causal** model without any position encoding is not fully order-blind. The causal mask breaks the symmetry, because position $t$ sees exactly $t$ tokens, and models can learn to infer position from that. They generally do worse than with explicit position information, but they are not as broken as a bidirectional model would be.

### 4.9 RoPE: rotary position embeddings

RoPE (Su et al., 2021) encodes position by **rotating** the query and key vectors. The angle of rotation is proportional to the token's position, so the dot product between a query and a key depends only on their relative offset.

#### The 2D case

Take a 2D query $q$ at position $m$ and a 2D key $k$ at position $n$. Rotate each by its position times a fixed angle $\theta$:

$$q' = R(m\theta)\, q, \qquad k' = R(n\theta)\, k, \qquad R(\phi) = \begin{pmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{pmatrix}.$$

Rotations are orthogonal and compose by adding angles, so

$$\langle q', k' \rangle = q^\top R(m\theta)^\top R(n\theta)\, k = q^\top R\big((n - m)\theta\big)\, k.$$

The attention score depends on the positions only through $n - m$. Shifting both tokens by the same amount changes nothing.

The complex-number view makes this even shorter. Treat the pair $(x_1, x_2)$ as $z = x_1 + i x_2$. Rotation by $m\theta$ is multiplication by $e^{im\theta}$, and the dot product is $\text{Re}(q' \overline{k'}) = \text{Re}\big(q \bar{k}\, e^{i(m-n)\theta}\big)$.

#### The general case

For even dimension $d$, split the vector into $d/2$ consecutive pairs and rotate pair $k$ (0-indexed) at position $i$ by the angle

$$\theta_{i,k} = \frac{i}{\Theta^{2k/d}}, \qquad k = 0, 1, \dots, \tfrac{d}{2} - 1, \qquad \Theta = 10{,}000.$$

The full rotation matrix $R^i$ is block-diagonal, with one $2 \times 2$ rotation per pair. The frequencies form a geometric series, as in sinusoidal embeddings: the first pairs rotate quickly and resolve nearby positions, the last pairs rotate slowly and resolve distant ones. Together they act like the hands of a clock running at different speeds.

#### Properties

- **No learned parameters.** The sines and cosines are fixed and can be precomputed for all positions up to the maximum sequence length.
- **Applied to queries and keys only**, never to values, and applied in **every** attention layer. Nothing is added to the token embeddings.
- **Applied per head**, on vectors of dimension $d_k = d/h$. The head dimension is treated as a batch dimension, and all heads use the same rotation.
- **Norm-preserving**, since rotations are orthogonal.
- One precomputed table can be shared by all layers.

#### Efficient implementation

Never build the $d \times d$ matrix. For each pair $(x_1, x_2)$ with angle $\phi$:

$$x_1' = x_1 \cos\phi - x_2 \sin\phi, \qquad x_2' = x_1 \sin\phi + x_2 \cos\phi.$$

```python
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len):
        super().__init__()
        freqs = theta ** (-torch.arange(0, d_k, 2).float() / d_k)          # (d_k/2,)
        angles = torch.outer(torch.arange(max_seq_len).float(), freqs)     # (max_seq_len, d_k/2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, token_positions):
        # x: (..., T, d_k)    token_positions: (..., T) integer positions
        cos, sin = self.cos[token_positions], self.sin[token_positions]    # (..., T, d_k/2)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)                                             # re-interleave pairs
```

The tables are registered as **buffers**, not parameters: they move with the module across devices but are not trained. `persistent=False` keeps them out of the state dict, since they can be recomputed.

A good test of an implementation: for random $q$ and $k$, the dot product of RoPE($q$, position $m$) with RoPE($k$, position $n$) should be unchanged when both positions are shifted by the same amount.

### Summary

- Linear layers have no bias and are stored as `(d_out, d_in)`. Initialization aims to preserve variance.
- RMSNorm rescales by the root mean square. Pre-norm keeps the residual path clean.
- SwiGLU is a gated FFN with three matrices and $d_\text{ff} \approx \frac{8}{3}d$.
- Attention is a softmax-weighted average of values, scaled by $\sqrt{d_k}$, restricted by a causal mask.
- Multi-head attention runs several attentions in parallel subspaces, with heads handled as a batch dimension.
- RoPE rotates queries and keys so that attention scores depend on relative position.

<a id="part-5"></a>

## 5. The full model

### 5.1 The Transformer block and the residual stream

A pre-norm Transformer block has two sublayers, each wrapped in a residual connection:

$$y = x + \text{MultiHeadSelfAttention}(\text{RMSNorm}(x))$$

$$z = y + \text{FFN}(\text{RMSNorm}(y))$$

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, rope=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
```

The input and output have the same shape `(B, T, d)`, so blocks stack freely.

#### The residual stream view

A helpful way to read this architecture: each position carries a $d$-dimensional vector, the **residual stream**, from the embedding layer to the output. No layer replaces it. Each sublayer *reads* from the stream (through a norm), computes something, and *adds* its result back.

- **Attention** is the only operation that moves information **between positions**.
- **The FFN** works on each position **independently**, transforming what attention gathered.
- **The identity path** means gradients reach every layer directly, and each layer only has to learn a correction to the running representation.

### 5.2 The decoder-only LM end to end

```
token IDs (B, T)
   │  Embedding                      (B, T, d)
   │  TransformerBlock × L           (B, T, d)
   │  RMSNorm (final)                (B, T, d)
   │  Linear d → V (LM head)         (B, T, V)
   ▼
logits
```

```python
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers,
                 num_heads, d_ff, rope_theta=10000.0):
        super().__init__()
        self.context_length = context_length
        rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length)
        self.token_embeddings = Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, rope) for _ in range(num_layers)]
        )
        self.ln_final = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, token_ids):                 # (B, T) -> (B, T, V)
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_final(x))
```

Points worth noticing:

- The model returns **logits**. Softmax is applied in the loss (in log-space) or at sampling time, never inside the model.
- The **context length** is the maximum $T$ the model handles. With RoPE it only sets the size of the precomputed sin/cos tables. Shorter sequences work unchanged.
- "Decoder-only" is a historical name. The original Transformer had an encoder and a decoder with cross-attention between them. A decoder-only model is that decoder with the cross-attention removed: a stack of causally masked self-attention blocks.
- There is **no dropout** here. Large-scale pretraining usually sees each token about once, so overfitting is not the main concern, and many modern LLMs train without it.

#### The hyperparameters

| Name | Meaning | Small example | GPT-2 small |
|---|---|---|---|
| `vocab_size` $V$ | tokens in the vocabulary | 10,000 | 50,257 |
| `context_length` | maximum sequence length | 256 | 1,024 |
| `d_model` $d$ | residual stream width | 512 | 768 |
| `num_layers` $L$ | number of blocks | 4 | 12 |
| `num_heads` $h$ | attention heads per block | 16 | 12 |
| `d_ff` | FFN inner width | 1,344 | 3,072 |

### 5.3 Weight tying and the output head

The embedding matrix ($V \times d$) maps token IDs to vectors. The LM head ($V \times d$) maps vectors to a score per token: logit $v$ is the dot product of the final hidden state with row $v$ of the head.

**Weight tying** (Press and Wolf, 2017) uses the same matrix for both. It saves $Vd$ parameters, a large share of a small model, and is motivated by the idea that the input and output representations of a token should live in the same space. GPT-2 ties its weights. Many recent large models do not, and the model in these notes keeps the two matrices separate.

If you do tie, initialization needs care: an embedding initialized with standard deviation 1 makes for very large initial logits when reused as the output head.

### 5.4 Resource accounting

Knowing where parameters, compute and memory go is what lets you predict whether a model fits on your hardware and how long it will take to train.

#### Parameters

| Component | Parameters |
|---|---|
| Token embedding | $Vd$ |
| Attention, per block | $4d^2$ (the Q, K, V and output projections) |
| SwiGLU FFN, per block | $3\, d\, d_\text{ff}$ |
| RMSNorm gains, per block | $2d$ |
| Final RMSNorm | $d$ |
| LM head | $Vd$ |

$$\text{total} = 2Vd + L\,(4d^2 + 3\,d\,d_\text{ff} + 2d) + d.$$

**Small example** ($V = 10{,}000$, $d = 512$, $d_\text{ff} = 1344$, $L = 4$):

- per block: $4 \cdot 512^2 + 3 \cdot 512 \cdot 1344 + 1024 = 1{,}048{,}576 + 2{,}064{,}384 + 1{,}024 = 3{,}113{,}984$
- blocks: $4 \times 3{,}113{,}984 = 12{,}455{,}936$
- embedding and head: $2 \times 5{,}120{,}000 = 10{,}240{,}000$
- total: about **22.7 million**. Nearly half is the two vocabulary matrices.

**GPT-2 XL-shaped example** ($V = 50{,}257$, $d = 1600$, $d_\text{ff} = 6400$, $L = 48$, $h = 25$):

- per block: $4 \cdot 1600^2 + 3 \cdot 1600 \cdot 6400 + 3200 = 10{,}240{,}000 + 30{,}720{,}000 + 3{,}200 = 40{,}963{,}200$
- blocks: $48 \times 40{,}963{,}200 = 1{,}966{,}233{,}600$
- embedding and head: $2 \times 80{,}411{,}200 = 160{,}822{,}400$
- total: about **2.13 billion** parameters, or **8.5 GB** in single precision (4 bytes each).

This is larger than the real GPT-2 XL (about 1.5 billion), because the real model has a two-matrix FFN and tied embeddings. At this scale the blocks dominate and the vocabulary matrices are under 8% of the total.

#### FLOPs

The rule of thumb: multiplying an $m \times n$ matrix by an $n \times p$ matrix costs $2mnp$ floating-point operations ($mnp$ multiplications and about as many additions). Matrix multiplications dominate the forward pass, so count only those.

For one sequence of length $T$:

| Operation | FLOPs |
|---|---|
| Q, K, V, O projections, per block | $4 \times 2Td^2 = 8Td^2$ |
| Attention scores $QK^\top$, per block | $2T^2 d$ (summed over heads: $h \cdot 2T^2 \cdot d/h$) |
| Weighted sum of values, per block | $2T^2 d$ |
| SwiGLU FFN, per block | $3 \times 2\,T\,d\,d_\text{ff} = 6\,T\,d\,d_\text{ff}$ |
| LM head | $2TdV$ |

$$\text{FLOPs} \approx L\,\big(8Td^2 + 4T^2 d + 6\,T\,d\,d_\text{ff}\big) + 2TdV.$$

For the GPT-2 XL-shaped model with $T = 1024$:

| Component | FLOPs | Share |
|---|---|---|
| FFN | $3.02 \times 10^{12}$ | 67% |
| Attention projections | $1.01 \times 10^{12}$ | 22% |
| Attention scores and value mixing ($T^2$ terms) | $0.32 \times 10^{12}$ | 7% |
| LM head | $0.16 \times 10^{12}$ | 4% |
| **Total** | $\approx 4.5 \times 10^{12}$ | |

What this shows:

- **At typical context lengths the FFN dominates**, followed by the attention projections. The famous quadratic term is a minority.
- **The quadratic term takes over for long contexts.** The linear terms grow with $T$ and the attention-matrix terms with $T^2$. They are equal when $4T^2 d = 8Td^2 + 6Td\,d_\text{ff}$, that is at $T = 2d + 1.5\,d_\text{ff}$. For this model that is $T = 12{,}800$.
- **Scaling the model up** shrinks the share of the LM head, since blocks scale as $L d^2$ and the head as $dV$. In small models the head and embeddings are a large fraction of both parameters and compute.
- Roughly, the forward pass costs about **$2 \times$ (non-embedding parameters) FLOPs per token**, since every weight takes part in one multiply-add per token. The backward pass costs about twice the forward pass, so a training step is about $6 \times$ parameters per token.

#### Memory

Training memory has four parts:

1. **Parameters**: $P$ floats.
2. **Gradients**: $P$ floats.
3. **Optimizer state**: $2P$ floats for Adam-family optimizers (first and second moments).
4. **Activations** saved for backpropagation. These scale with batch size: roughly $B \cdot T \cdot d$ floats for each of several intermediate tensors per block, plus $B \cdot h \cdot T^2$ per block for the attention matrices.

So the fixed cost is about $4P$ floats ($16P$ bytes in single precision), and the activation cost grows linearly with batch size. For the 2.13-billion-parameter example, the fixed part alone is about 34 GB, before any activations. That is why batch size is the first thing to reduce when memory runs out, and why large models train in lower precision.

### Summary

- A block is two pre-norm residual updates: attention, then FFN. The residual stream carries the representation through the whole stack.
- The LM is embedding → $L$ blocks → final norm → linear head, and it returns logits.
- Parameters: $2Vd + L(4d^2 + 3\,d\,d_\text{ff})$, up to small terms. Compute per token is about twice the non-embedding parameter count.
- The FFN dominates compute at ordinary context lengths. Attention's $T^2$ terms dominate only for very long contexts.

<a id="part-6"></a>

## 6. Optimization

Training means finding parameters $\theta$ that minimize the loss $L(\theta)$. Every optimizer here follows the same loop: sample a batch, compute the loss, backpropagate to get the gradient $g_t = \nabla_\theta L(\theta_t; \text{batch}_t)$, and update the parameters.

### 6.1 SGD and the effect of the learning rate

Stochastic gradient descent takes a step against the gradient:

$$\theta_{t+1} = \theta_t - \alpha_t\, g_t.$$

"Stochastic" because $g_t$ comes from a random mini-batch: a noisy but unbiased estimate of the full gradient, at a small fraction of the cost.

The **learning rate** $\alpha$ is the most important hyperparameter in training:

- **Too small**: the loss falls, but slowly. The compute budget runs out before convergence.
- **Well chosen**: fast, stable decrease.
- **Too large**: steps overshoot. The loss oscillates, climbs, or overflows to `inf`/`NaN`.

On a simple quadratic bowl with curvature $\lambda$, gradient descent converges only if $\alpha < 2/\lambda$. Beyond that threshold each step lands farther from the minimum than it started. Deep networks have different curvature in different directions, and the steepest direction caps the learning rate for all of them. This is the basic motivation for adaptive methods.

A learning rate can also vary over time. A simple example is $\alpha_t = \alpha/\sqrt{t+1}$: large steps early for fast progress, smaller steps later to settle. Section 6.4 covers the schedule used in practice.

### 6.2 Momentum, RMSProp, Adam: the lineage

AdamW is the end of a line of fixes to SGD. Each one addresses a specific failure.

**Momentum.** SGD zigzags across steep directions while crawling along shallow ones. Momentum keeps an exponential moving average of gradients and steps along it:

$$m_t = \beta\, m_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \alpha\, m_t.$$

Oscillating components cancel in the average and consistent components accumulate.

**AdaGrad.** Gives each parameter its own learning rate by dividing by the root of the sum of its squared gradients so far. Parameters with rare or small gradients take larger steps. The problem: the sum only grows, so the effective learning rate decays to zero.

**RMSProp.** Replaces AdaGrad's sum with an exponential moving average, so the scaling tracks the recent gradient magnitude and does not decay forever:

$$v_t = \beta\, v_{t-1} + (1-\beta)\, g_t^2, \qquad \theta_{t+1} = \theta_t - \alpha\, \frac{g_t}{\sqrt{v_t} + \epsilon}.$$

**Adam** (Kingma and Ba, 2015) combines momentum (a first-moment estimate $m$) with RMSProp (a second-moment estimate $v$), and adds bias correction.

An intuition for the Adam update $m/\sqrt{v}$: it is close to a signal-to-noise ratio per parameter. If a parameter's gradient is consistent in sign, $|m| \approx \sqrt{v}$ and the step size is about $\alpha$. If the gradient is noisy and keeps flipping sign, $|m| \ll \sqrt{v}$ and the step shrinks. The update is also invariant to rescaling the loss, and the size of each parameter's step is bounded by roughly $\alpha$, which makes the learning rate much easier to choose than in SGD.

### 6.3 AdamW

AdamW (Loshchilov and Hutter, 2019) is Adam with a corrected treatment of weight decay. It is the standard optimizer for training Transformers.

#### The algorithm

Hyperparameters: learning rate $\alpha$, moment decay rates $\beta_1, \beta_2$, stability constant $\epsilon$, weight decay $\lambda$. State: $m = 0$, $v = 0$, both the same shape as $\theta$. For $t = 1, 2, \dots$:

$$
\begin{aligned}
g &\leftarrow \nabla_\theta L(\theta; \text{batch}_t) \\
m &\leftarrow \beta_1 m + (1 - \beta_1)\, g \\
v &\leftarrow \beta_2 v + (1 - \beta_2)\, g^2 \\
\alpha_t &\leftarrow \alpha\, \frac{\sqrt{1 - \beta_2^{\,t}}}{1 - \beta_1^{\,t}} \\
\theta &\leftarrow \theta - \alpha_t\, \frac{m}{\sqrt{v} + \epsilon} \\
\theta &\leftarrow \theta - \alpha \lambda\, \theta
\end{aligned}
$$

All operations are element-wise.

#### Bias correction

$m$ and $v$ start at zero, so early on they underestimate the true averages. If the gradient were a constant $g$, then after $t$ steps $m_t = (1 - \beta_1^t)\, g$. Dividing by $(1 - \beta_1^t)$ undoes the shrinkage, and similarly for $v$ with $\beta_2$. The algorithm above folds both corrections into the adjusted step size $\alpha_t$.

The correction matters most for $v$: with $\beta_2 = 0.999$, the uncorrected $v$ after one step is 1000 times too small, and the first updates would be enormous. As $t$ grows, both factors approach 1 and the correction disappears.

#### Decoupled weight decay

Weight decay shrinks the weights a little at every step, which regularizes the model and keeps weight norms from drifting upward.

With plain SGD, adding an L2 penalty $\frac{\lambda}{2}\lVert\theta\rVert^2$ to the loss is the same thing as weight decay: the penalty's gradient is $\lambda\theta$, so each step subtracts $\alpha\lambda\theta$.

With Adam they differ. If the penalty goes into the loss, its gradient $\lambda\theta$ passes through the adaptive scaling and gets divided by $\sqrt{v}$. Parameters with large gradients are then regularized *less*, and the amount of regularization becomes entangled with the gradient statistics.

AdamW **decouples** the two: the decay is applied directly to the weights (the last line of the algorithm), outside the adaptive update. Every weight shrinks by the same factor $(1 - \alpha\lambda)$ regardless of its gradient history.

#### Typical values

| Hyperparameter | Common values |
|---|---|
| $\beta_1$ | 0.9 |
| $\beta_2$ | 0.999 by default. LLM training often uses 0.95 to 0.98, which adapts faster to changing gradient scales |
| $\epsilon$ | $10^{-8}$ |
| $\lambda$ | 0.01 to 0.1 |
| peak $\alpha$ | around $10^{-4}$ to $10^{-3}$, tuned per model |

It is common practice to exclude gains, biases and sometimes embeddings from weight decay, using separate parameter groups.

#### Cost

AdamW keeps two extra tensors per parameter, so optimizer state is twice the size of the model. Per step it does a handful of element-wise operations per parameter, which is negligible next to the forward and backward passes.

#### Implementation

```python
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2) = group["lr"], group["betas"]
            eps, wd = group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"] += 1
                t, m, v = state["t"], state["m"], state["v"]
                m.mul_(b1).add_(p.grad, alpha=1 - b1)
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                step_size = lr * math.sqrt(1 - b2**t) / (1 - b1**t)
                p.addcdiv_(m, v.sqrt().add_(eps), value=-step_size)
                p.mul_(1 - lr * wd)
        return loss
```

Implementations differ in small details, such as whether $\epsilon$ is added before or after bias-correcting $v$, and whether decay is applied before or after the gradient step. The differences are of order $\epsilon$ or $\alpha^2\lambda$ and do not matter in practice, but they explain why two correct implementations may not match to the last digit.

### 6.4 Learning-rate schedules

A constant learning rate is rarely best. The standard schedule for Transformers is **linear warmup followed by cosine decay**.

With peak rate $\alpha_\text{max}$, final rate $\alpha_\text{min}$, warmup length $T_w$ and total cosine length $T_c$:

$$
\alpha_t =
\begin{cases}
\dfrac{t}{T_w}\, \alpha_\text{max} & t < T_w \\[2ex]
\alpha_\text{min} + \dfrac{1}{2}\left(1 + \cos\!\left(\pi\, \dfrac{t - T_w}{T_c - T_w}\right)\right)(\alpha_\text{max} - \alpha_\text{min}) & T_w \le t \le T_c \\[2ex]
\alpha_\text{min} & t > T_c
\end{cases}
$$

```python
def lr_cosine_schedule(t, lr_max, lr_min, warmup_iters, cosine_iters):
    if t < warmup_iters:
        return t / warmup_iters * lr_max
    if t <= cosine_iters:
        progress = (t - warmup_iters) / (cosine_iters - warmup_iters)
        return lr_min + 0.5 * (1 + math.cos(math.pi * progress)) * (lr_max - lr_min)
    return lr_min
```

**Why warm up.** At the start, the weights are random, gradients are large and change direction quickly, and Adam's second-moment estimate is based on only a few samples. Full-size steps at this point can push the model into a bad region from which it recovers slowly or not at all. Ramping up over the first few hundred to few thousand steps avoids this. Pre-norm models are less sensitive to it than post-norm ones, but warmup is cheap insurance.

**Why decay.** Early in training, large steps make fast progress. Late in training, gradient noise at a high learning rate keeps the parameters bouncing around a minimum without settling into it. Lowering the rate reduces that noise floor. Cosine decay is one smooth way of doing it, popular because it has few knobs and works well. Linear decay behaves similarly.

In PyTorch the schedule is applied by setting the rate on each parameter group before the optimizer step:

```python
for group in optimizer.param_groups:
    group["lr"] = lr_cosine_schedule(it, lr_max, lr_min, warmup_iters, cosine_iters)
```

### 6.5 Gradient clipping

Occasionally a batch produces a very large gradient: an unusual example, or a sharp region of the loss surface. A single such step can undo a lot of progress or cause divergence.

**Gradient norm clipping** (Pascanu et al., 2013) caps the size of the update. Compute the L2 norm of the gradient over **all** parameters together, and if it exceeds a threshold $M$, scale the whole gradient down:

$$g \leftarrow g \cdot \frac{M}{\lVert g \rVert_2 + \epsilon} \quad \text{if } \lVert g \rVert_2 > M,$$

with a small $\epsilon$ (such as $10^{-6}$) for numerical stability.

```python
def clip_gradients(parameters, max_norm, eps=1e-6):
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
    if total_norm > max_norm:
        for g in grads:
            g.mul_(max_norm / (total_norm + eps))
```

Details that matter:

- The norm is **global**: one number for the whole model, not per tensor. Scaling everything by the same factor preserves the gradient's direction and changes only its length.
- Clipping happens **after** `loss.backward()` and **before** `optimizer.step()`.
- A common threshold is $M = 1.0$.
- The pre-clipping gradient norm is worth logging. A healthy run has a fairly stable norm, and spikes often precede divergence.

### 6.6 How an optimizer is structured in PyTorch

A PyTorch optimizer subclasses `torch.optim.Optimizer`. The pieces:

- **`__init__(params, ...)`** passes the parameters and a dict of default hyperparameters to the base class.
- **`self.param_groups`** is a list of dicts, each with a `"params"` list and its own hyperparameters. Groups allow different settings for different parameters, for example no weight decay on gains.
- **`self.state[p]`** is a per-parameter dict for whatever the optimizer needs to remember across steps (step count, moments).
- **`step()`** reads `p.grad` for each parameter and updates `p.data` in place. Updates run under `torch.no_grad()`, since they are not part of the computation graph.
- **`zero_grad()`** clears gradients. PyTorch *accumulates* gradients across `backward()` calls, so forgetting this adds each new gradient to the old ones.
- **`state_dict()` / `load_state_dict()`** serialize the optimizer state for checkpointing (chapter 7).

The canonical training step:

```python
optimizer.zero_grad()
loss = cross_entropy(model(x), y)
loss.backward()
clip_gradients(model.parameters(), max_norm=1.0)
optimizer.step()
```

### Summary

- SGD steps against the gradient. The learning rate decides between slow, fast and divergent.
- Adam scales each parameter's step by a running estimate of its gradient magnitude, with momentum and bias correction.
- AdamW applies weight decay directly to the weights, outside the adaptive update.
- Warm up linearly, then decay along a cosine. Clip the global gradient norm.

<a id="part-7"></a>

## 7. Training in practice

The model, loss and optimizer are in place. This chapter covers the plumbing that turns them into a training run: feeding data, saving progress, the loop itself, and how to choose and debug hyperparameters.

### 7.1 Data loading

#### The dataset is one long array

After tokenization, the whole training corpus is a single 1-D array of token IDs, with documents separated by the `<|endoftext|>` token:

```
[ story 1 tokens ..., <|endoftext|>, story 2 tokens ..., <|endoftext|>, ... ]
```

There is no padding and no per-document structure. A training example is any window of `context_length + 1` consecutive tokens: the first $T$ are the input, and the same window shifted by one is the target. A window may straddle a document boundary. That is fine: the model learns that after `<|endoftext|>` a new, unrelated document begins.

#### Sampling a batch

```python
import numpy as np

def get_batch(data, batch_size, context_length, device):
    # data: 1-D array of token IDs
    starts = np.random.randint(0, len(data) - context_length, size=batch_size)
    x = np.stack([data[i : i + context_length] for i in starts])
    y = np.stack([data[i + 1 : i + context_length + 1] for i in starts])
    x = torch.from_numpy(x.astype(np.int64)).to(device)
    y = torch.from_numpy(y.astype(np.int64)).to(device)
    return x, y
```

Notes:

- The largest valid start is `len(data) - context_length - 1`, so that the target window still fits. `np.random.randint`'s upper bound is exclusive, which gives exactly that.
- IDs are stored compactly (for example `uint16`) and cast to `int64` only for the batch, since embedding lookups expect 64-bit indices.
- Sampling random windows is simpler than iterating in epochs, and with a large corpus the difference is negligible. Each step is an independent random sample of the data.

#### Memory-mapped arrays

A tokenized corpus may be larger than RAM. A **memory map** makes a file on disk look like an array without loading it: the operating system pages in only the parts that are accessed.

```python
data = np.memmap("train_tokens.bin", dtype=np.uint16, mode="r")
# or, for a .npy file:
data = np.load("train_tokens.npy", mmap_mode="r")
```

`get_batch` then touches only `batch_size` small slices per step. The `dtype` passed to `np.memmap` must match the one the file was written with. A mismatch produces garbage silently, so check that the maximum ID is below the vocabulary size.

Keep a separate **validation** array, tokenized with the same tokenizer and never trained on.

### 7.2 Checkpointing

Long runs get interrupted, and trained models need to be loadable later. A checkpoint needs everything required to resume as if nothing had happened:

- the **model** parameters,
- the **optimizer** state (for AdamW: the moments and step counts),
- the **iteration** number, which determines the learning-rate schedule.

```python
def save_checkpoint(model, optimizer, iteration, out):
    torch.save(
        {"model": model.state_dict(),
         "optimizer": optimizer.state_dict(),
         "iteration": iteration},
        out,
    )

def load_checkpoint(src, model, optimizer):
    ckpt = torch.load(src)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["iteration"]
```

Why the optimizer state matters: resuming with fresh moments means the first updates after the restart use poorly estimated statistics, which shows up as a bump in the loss curve.

Good habits:

- Save the **model configuration** (and the tokenizer path) alongside the weights, so a checkpoint can be loaded without guessing hyperparameters.
- Save periodically, and keep the best checkpoint by validation loss as well as the latest.
- Pass `map_location` to `torch.load` when loading on a different device from the one that saved.

### 7.3 The training loop

```python
model = TransformerLM(**model_config).to(device)
optimizer = AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)

for it in range(start_iter, max_iters):
    lr = lr_cosine_schedule(it, lr_max, lr_min, warmup_iters, max_iters)
    for group in optimizer.param_groups:
        group["lr"] = lr

    x, y = get_batch(train_data, batch_size, context_length, device)
    loss = cross_entropy(model(x), y)

    optimizer.zero_grad()
    loss.backward()
    clip_gradients(model.parameters(), max_norm=1.0)
    optimizer.step()

    if it % eval_interval == 0:
        val_loss = estimate_loss(model, val_data)      # average over several batches
        log(it, train_loss=loss.item(), val_loss=val_loss, lr=lr)
    if it % ckpt_interval == 0:
        save_checkpoint(model, optimizer, it, ckpt_path)
```

Validation loss is estimated without gradients and averaged over several batches, since one batch is too noisy:

```python
@torch.no_grad()
def estimate_loss(model, data, num_batches=20):
    model.eval()
    losses = [cross_entropy(model(x), y).item()
              for x, y in (get_batch(data, batch_size, context_length, device)
                           for _ in range(num_batches))]
    model.train()
    return sum(losses) / len(losses)
```

#### Make everything configurable and logged

Experiments are only useful if they can be reproduced and compared.

- Drive the script from a config file or command-line arguments. Never edit constants in the code between runs.
- Log training loss, validation loss, learning rate and gradient norm against both **step count** and **wall-clock time**. An experiment tracker such as Weights & Biases makes comparing runs much easier.
- Record the full configuration and the random seed with every run.

#### Reading loss curves

| What you see | Likely meaning |
|---|---|
| Initial loss far from $\ln V$ | Bug in the model, initialization or loss |
| Loss flat from the start | Learning rate far too low, gradients not flowing, or a data bug |
| Loss falls, then jumps or becomes `NaN` | Learning rate too high, no clipping, or numerical overflow |
| Training loss falls, validation loss rises | Overfitting: too little data for the model size |
| Training and validation fall together, then flatten | Normal. Later gains need more steps, data or capacity |
| A bump right after resuming | Optimizer state or schedule position was not restored |

#### Debugging order

Before a long run:

1. **Check shapes and the initial loss.** It should be about $\ln V$.
2. **Overfit a single batch.** Train on one fixed batch for a few hundred steps. The loss should fall close to zero. If it does not, the model or optimizer has a bug, and no amount of data will help.
3. **Run a small configuration** for a few minutes and confirm that validation loss decreases and samples start to look like language.
4. Only then launch the full run.

#### Speed

The same code can be several times faster with a few changes: run on a GPU (`cuda`) or Apple Silicon (`mps`), compile the model with `torch.compile`, allow lower-precision matrix multiplication with `torch.set_float32_matmul_precision("high")`, and use mixed precision where supported. Measure tokens per second so that improvements are visible.

### 7.4 Hyperparameter sensitivity

#### A reference configuration

A good small-scale setup, the one CS336 uses for TinyStories:

| Hyperparameter | Value |
|---|---|
| Vocabulary size | 10,000 |
| Context length | 256 |
| `d_model` | 512 |
| `d_ff` | 1,344 |
| Layers | 4 |
| Heads | 16 |
| RoPE $\Theta$ | 10,000 |
| Total tokens processed | 327,680,000 |

The model has about 22.7 million parameters. The token budget is the product

$$\text{tokens processed} = \text{batch size} \times \text{steps} \times \text{context length},$$

so 327,680,000 tokens corresponds, for example, to batch size 128 for 10,000 steps, or batch size 32 for 40,000 steps. With sensible optimizer settings this reaches a validation loss of about 1.45 nats per token and produces fluent short stories.

Fixing the token budget is what makes comparisons fair: a run with a larger batch must take proportionally fewer steps.

#### Learning rate

The learning rate is the first thing to tune. Sweep it on a **logarithmic** grid, for example $10^{-4}, 3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}$, and plot the final loss against it. The typical picture:

- The curve is U-shaped: slow convergence on the left, divergence on the right.
- The best learning rate usually sits **just below** the point where training becomes unstable. This folk rule is known as training "at the edge of stability." Find the smallest rate that diverges, and try values a little under it.
- Warmup and gradient clipping widen the stable range.

#### Batch size

- A larger batch gives a **less noisy gradient**: the noise standard deviation falls as $1/\sqrt{B}$.
- Less noise supports a **larger learning rate**. As a rule of thumb the best learning rate grows with batch size, roughly linearly at first and then more slowly.
- At a fixed token budget, a larger batch means **fewer updates**. Past some point the cleaner gradient does not make up for the lost steps, and the final loss gets worse.
- On a GPU, larger batches cost little extra time per step until memory or compute saturates, so throughput (tokens per second) improves with batch size up to the hardware limit.

So tune batch size and learning rate together, retuning the learning rate for each batch size, and compare at equal token budgets and by wall-clock time.

#### Other knobs, roughly in order of importance

1. Peak learning rate.
2. Batch size, with the learning rate retuned.
3. Warmup length and schedule shape.
4. Weight decay and $\beta_2$.
5. Model shape: at a fixed parameter count, depth versus width, and number of heads.

Change one thing at a time, and keep a log of what was tried and what happened.

### Summary

- Training data is one long token array. A batch is a set of random windows, with targets shifted by one.
- Memory-map large datasets. Checkpoint the model, the optimizer and the iteration.
- Verify the initial loss, overfit one batch, then scale up.
- Tune the learning rate first, on a log grid. The best value is usually just under the unstable one.

<a id="part-8"></a>

## 8. Text generation

A trained language model gives a distribution over the next token. Generating text means using that distribution repeatedly. This procedure is called **decoding**.

### 8.1 Autoregressive decoding

1. Start with a prompt, encoded as token IDs.
2. Run the model on the sequence. Take the logits at the **last** position: these describe the next token.
3. Turn the logits into a distribution and pick a token from it.
4. Append the token to the sequence.
5. Repeat until the model produces `<|endoftext|>` or a maximum length is reached.

Details:

- The model outputs logits for every position, but only the last one is new. Earlier positions predict tokens that are already known.
- If the sequence grows beyond the model's context length, feed only the most recent `context_length` tokens.
- `<|endoftext|>` is how the model signals that a document is finished. It learned this because every training document ends with that token.
- Run under `torch.no_grad()` and in eval mode.

This simple loop recomputes the whole sequence at every step, costing $O(T^2)$ token-evaluations for $T$ generated tokens. Production systems use a **KV cache**: thanks to the causal mask, the keys and values of earlier positions never change, so they can be stored and only the new token needs processing.

#### How to pick the token

- **Greedy decoding** always takes the most probable token. It is deterministic, and it tends to produce repetitive, generic text that gets stuck in loops.
- **Pure sampling** draws from the model's full distribution. It is diverse, but small models put too much total mass on the long tail of poor tokens. Each bad token is individually unlikely, yet together they are picked often enough that one eventually derails the text.

The practical methods sit between these two and reshape the distribution before sampling.

### 8.2 Temperature

Divide the logits by a temperature $\tau > 0$ before the softmax:

$$p_i = \frac{\exp(v_i / \tau)}{\sum_j \exp(v_j / \tau)}.$$

| Temperature | Effect |
|---|---|
| $\tau = 1$ | The model's own distribution |
| $\tau < 1$ | Sharper: likely tokens gain probability. More focused and conservative |
| $\tau \to 0$ | Approaches greedy decoding |
| $\tau > 1$ | Flatter: unlikely tokens gain probability. More diverse, more errors |
| $\tau \to \infty$ | Approaches the uniform distribution |

Temperature rescales the gaps between logits. It never changes the *ranking* of tokens, only how strongly the ranking is enforced. An exact $\tau = 0$ would divide by zero, so implement it as an argmax.

### 8.3 Top-k and top-p sampling

Both methods **truncate** the distribution: remove the unreliable tail, renormalize what is left, and sample from that.

#### Top-k

Keep the $k$ most probable tokens. It is simple, but a fixed $k$ fits no situation well. When the model is confident (one obvious continuation), $k = 50$ still lets in 49 poor choices. When the model is rightly uncertain (many reasonable continuations), $k = 50$ may cut off good ones.

#### Top-p (nucleus sampling)

Top-p (Holtzman et al., 2020) adapts the cutoff to the shape of the distribution. Keep the **smallest set of most-probable tokens whose total probability is at least $p$**:

$$
P(x_{t+1} = i) =
\begin{cases}
\dfrac{q_i}{\sum_{j \in V(p)} q_j} & i \in V(p) \\[1.5ex]
0 & \text{otherwise}
\end{cases}
$$

where $q$ is the (temperature-scaled) distribution and $V(p)$ is the smallest set of top tokens with $\sum_{j \in V(p)} q_j \ge p$.

To compute it: sort probabilities in descending order, take the cumulative sum, and keep tokens up to and including the first one at which the cumulative sum reaches $p$.

Example with $p = 0.9$:

| Token | Probability | Cumulative | Kept? |
|---|---|---|---|
| A | 0.50 | 0.50 | yes |
| B | 0.30 | 0.80 | yes |
| C | 0.15 | 0.95 | yes (this one crosses 0.9) |
| D | 0.04 | 0.99 | no |
| E | 0.01 | 1.00 | no |

The kept probabilities are renormalized to $0.50/0.95$, $0.30/0.95$, $0.15/0.95$.

When the model is confident, the nucleus is one or two tokens. When it is uncertain, the nucleus is large. Typical values are $p$ between 0.9 and 0.95, often combined with a temperature a little below 1.

#### Implementation

```python
@torch.no_grad()
def generate(model, ids, max_new_tokens, context_length,
             temperature=1.0, top_p=1.0, eos_id=None):
    # ids: (1, T) tensor of prompt token IDs
    model.eval()
    for _ in range(max_new_tokens):
        logits = model(ids[:, -context_length:])[:, -1, :]          # (1, V)
        probs = torch.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            sorted_p, sorted_idx = probs.sort(dim=-1, descending=True)
            cum = sorted_p.cumsum(dim=-1)
            # drop a token if the mass strictly before it already reaches top_p
            sorted_p[cum - sorted_p >= top_p] = 0.0
            probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_p)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        next_id = torch.multinomial(probs, num_samples=1)           # (1, 1)
        ids = torch.cat([ids, next_id], dim=-1)
        if eos_id is not None and next_id.item() == eos_id:
            break
    return ids
```

The condition `cum - sorted_p >= top_p` compares the mass *before* each token with $p$. This keeps the token that crosses the threshold, and always keeps at least the top token.

#### Choosing settings

- Low temperature with small $p$: safe, repetitive, good for factual or structured output.
- Temperature near 1 with $p$ near 1: creative, less reliable.
- When generated text is bad, look at samples at several settings before blaming the model. Conversely, no decoding setting fixes an undertrained model.

Sample quality is also a useful qualitative check during training, alongside the loss: a small model trained on simple stories should produce grammatical, mostly coherent stories, with characters and events that persist across sentences.

### Summary

- Generation feeds the model its own output, one token at a time, until `<|endoftext|>`.
- Temperature sharpens or flattens the distribution without changing token ranks.
- Top-p keeps the smallest high-probability set with mass at least $p$, adapting to the model's confidence.

<a id="part-9"></a>

## 9. What the design choices buy you

The architecture in these notes differs from the 2017 Transformer in several ways. The way to find out whether a design choice matters is an **ablation**: remove or change one component, keep everything else fixed, and compare learning curves.

Ground rules for a fair ablation:

- Change **one** thing at a time.
- Hold the token budget, model size and data fixed.
- **Retune the learning rate** for each variant. A variant that fails at the baseline's learning rate may be fine at a lower one, and the fair comparison is best against best.
- Compare validation loss against both steps and wall-clock time.

The results below are the typical qualitative outcomes at small scale. Exact numbers depend on the setup, so treat them as predictions to check with your own runs.

### 9.1 Ablations

#### Removing normalization

Delete every RMSNorm from the blocks.

- **Expectation:** at the learning rate that was best with normalization, training becomes unstable or diverges. Without normalization, the scale of the residual stream is unconstrained and grows with depth, so activations and gradients can blow up.
- At a **lower learning rate** the model usually trains, but more slowly and to a worse final loss.
- **Takeaway:** normalization is mainly an *optimization* aid. It keeps activations at a predictable scale, which is what allows large learning rates.

#### Pre-norm versus post-norm

Move the norm from the sublayer input to after the residual addition:

$$z = \text{RMSNorm}\big(x + \text{Attn}(x)\big), \qquad y = \text{RMSNorm}\big(z + \text{FFN}(z)\big).$$

- **Expectation:** with only a few layers, post-norm often trains to a similar loss. The differences are small and show up mostly as greater sensitivity to learning rate and warmup.
- The gap widens with **depth**. Post-norm puts a normalization on the residual path in every layer, which hampers gradient flow through deep stacks. Pre-norm keeps the identity path clean.
- **Takeaway:** pre-norm buys robustness and scalability more than raw quality in shallow models. This is why it became the default as models got deeper.

#### Removing position information

Drop RoPE and add nothing in its place.

- **Expectation:** the model still learns, and ends at a somewhat worse loss.
- This is less catastrophic than it sounds, because of the causal mask. A bidirectional model without positions would see a bag of tokens. A causal model's position $t$ attends over exactly $t$ tokens, which breaks the symmetry, and the network can learn to recover positional information from it.
- **Takeaway:** explicit relative-position information helps, but causal attention is not position-blind without it.

#### SwiGLU versus a plain SiLU FFN

Replace the gated FFN with $W_2\, \text{SiLU}(W_1 x)$. To keep the parameter count matched, set $d_\text{ff} = 4d$ for the two-matrix version against $\frac{8}{3}d$ for SwiGLU.

- **Expectation:** a small difference, usually in favor of SwiGLU.
- **Takeaway:** gating is a modest, consistent improvement. Matching parameters is essential here, since otherwise the comparison measures model size.

#### The general lesson

At small scale most of these choices make modest differences, and learning-rate tuning often matters more than any one of them. Their value shows at scale: deeper models, longer training, and less room for per-run tuning. Small ablations are still worth running, because they build the intuition and the experimental habits that large runs depend on.

### 9.2 Small clean data versus large messy data

Two datasets illustrate how much the data matters.

**TinyStories** (Eldan and Li, 2023) is a synthetic corpus of short stories written with a vocabulary a young child would understand. The language is simple and the distribution is narrow.

**OpenWebText** (Gokaslan et al., 2019) is an open recreation of the web text GPT-2 was trained on: news, blogs, forums, code snippets, on every topic.

Train the same architecture with the same compute on both and the outcomes differ sharply:

| | TinyStories | OpenWebText |
|---|---|---|
| Typical vocabulary size | 10,000 | 32,000 |
| Validation loss | low | much higher |
| Samples from a small model | fluent, coherent short stories | locally grammatical, globally incoherent |

Why:

- **Entropy of the data.** Web text is far less predictable than children's stories. Even a perfect model would have a higher loss on it.
- **Capacity and compute.** A model with tens of millions of parameters can more or less master TinyStories. The same model on web text is badly undersized, and the budget is orders of magnitude short of what GPT-2-scale training used.
- **Vocabulary.** A larger vocabulary makes each individual prediction harder, since it is a choice among more options.

Two cautions that follow:

- **Losses are not comparable across datasets or tokenizers.** A loss of 1.5 on TinyStories and 4 on OpenWebText do not mean the second model is "worse" in any absolute sense. Compare models on the same data with the same tokenizer, or use bits per byte.
- **Sample quality tracks the difficulty of the distribution.** The TinyStories result shows that small models can produce coherent language when the distribution is narrow enough. Coherence on open-domain text needs far more parameters, data and compute.

#### Beyond the baseline

Once the baseline works, common things to try within a fixed compute budget:

- Tie the embedding and output weights.
- Adjust depth versus width, and the number of heads.
- Tune $\beta_2$, weight decay, warmup and the peak learning rate.
- Use mixed precision and `torch.compile` to process more tokens in the same time.
- Trade batch size against the number of steps.

When the budget is wall-clock time, throughput improvements are often worth more than architectural ones: a model that sees twice as many tokens usually beats a cleverer model that sees half as many.

### 9.3 The 2017 Transformer versus a modern LLM

| Aspect | Original Transformer (2017) | Modern decoder-only LM (these notes) |
|---|---|---|
| Structure | Encoder-decoder with cross-attention | Decoder-only: causal self-attention |
| Norm placement | Post-norm | Pre-norm, plus a final norm |
| Norm type | LayerNorm (mean and variance, gain and bias) | RMSNorm (scale only, gain only) |
| FFN | ReLU, $d_\text{ff} = 4d$, two matrices | SwiGLU, $d_\text{ff} \approx \frac{8}{3}d$, three matrices |
| Position | Sinusoidal vectors added to embeddings | RoPE applied to queries and keys in every layer |
| Biases | In linear layers and norms | None |
| Dropout | 0.1 throughout | Often none in large-scale pretraining |
| Tokenization | Subwords learned over pre-split words | Byte-level BPE |
| Optimizer | Adam | AdamW with decoupled weight decay |
| Schedule | Warmup, then inverse-square-root decay | Warmup, then cosine decay |
| Task | Translation | Next-token prediction on raw text |

The core idea, stacked self-attention and feed-forward layers on a residual stream, is unchanged. Nearly everything around it has been simplified or replaced, and most of the replacements point the same way: fewer parameters that do not earn their keep, cleaner gradient flow, and better behavior at large depth and long context.

<a id="part-10"></a>

## Appendix

### A. Tensor shape cheat sheet

$B$ batch, $T$ sequence length, $d$ model width, $h$ heads, $d_k = d/h$, $V$ vocabulary size.

| Module | Input | Output | Parameters |
|---|---|---|---|
| Embedding | `(B, T)` ints | `(B, T, d)` | `(V, d)` |
| Linear | `(..., d_in)` | `(..., d_out)` | `(d_out, d_in)` |
| RMSNorm | `(..., d)` | `(..., d)` | `(d,)` |
| SwiGLU | `(..., d)` | `(..., d)` | `(d_ff, d)`, `(d, d_ff)`, `(d_ff, d)` |
| RoPE | `(..., T, d_k)` and positions `(..., T)` | `(..., T, d_k)` | none (buffers `(max_len, d_k/2)`) |
| Scaled dot-product attention | Q `(..., n, d_k)`, K `(..., m, d_k)`, V `(..., m, d_v)`, mask `(..., n, m)` | `(..., n, d_v)` | none |
| Multi-head self-attention | `(B, T, d)` | `(B, T, d)` | four `(d, d)` matrices |
| Transformer block | `(B, T, d)` | `(B, T, d)` | attention + FFN + two norms |
| Transformer LM | `(B, T)` ints | `(B, T, V)` logits | everything |
| Cross-entropy | logits `(..., V)`, targets `(...)` | scalar | none |

Inside multi-head attention:

```
x                       (B, T, d)
q, k, v after proj      (B, T, d)
split heads             (B, h, T, d_k)
attention scores        (B, h, T, T)
attention output        (B, h, T, d_k)
merge heads             (B, T, d)
output projection       (B, T, d)
```

### B. einsum and einops primer

#### einsum

`torch.einsum` names each dimension with a letter. Letters that appear in the inputs but not in the output are summed over.

| Operation | einsum |
|---|---|
| Matrix-vector product $y = Wx$ | `"oi,i->o"` |
| Batched linear layer | `"...i,oi->...o"` |
| Matrix product | `"ij,jk->ik"` |
| Batched dot products $QK^\top$ | `"...nd,...md->...nm"` |
| Weighted sum of values | `"...nm,...mv->...nv"` |
| Outer product | `"i,j->ij"` |

The `...` stands for any number of leading batch dimensions. The advantage over chains of `transpose` and `@` is that the string documents what each dimension means and makes it hard to multiply along the wrong axis.

#### einops

`einops.rearrange` does reshapes and transposes with named axes:

```python
from einops import rearrange

# split heads: (B, T, h*d_k) -> (B, h, T, d_k)
x = rearrange(x, "b t (h d) -> b h t d", h=num_heads)

# merge heads: (B, h, T, d_k) -> (B, T, h*d_k)
x = rearrange(x, "b h t d -> b t (h d)")
```

Parentheses group axes that are flattened together. The equivalent `view` and `transpose` calls are easy to get subtly wrong, for example by reshaping without transposing, which scrambles the data while producing the right shape.

### C. Common bugs

#### Tokenizer

- Decoding token by token. Concatenate all bytes first, then decode once.
- Decoding without `errors="replace"`, which crashes on invalid model output.
- Letting the pre-tokenizer split special tokens, or forgetting `re.escape`.
- With overlapping special tokens, not matching the longest first.
- Applying merges in the wrong order during encoding. Use merge rank.
- Counting pairs across pre-token boundaries.
- Wrong tie-breaking: comparing strings where the rule compares `bytes`, or taking the smallest pair where it says greatest.
- Stale pair counts after a merge: forgetting to decrement the neighbors' old pairs.
- Storing IDs in `uint16` with a vocabulary larger than 65,536.

#### Model

- Weight stored as `(d_in, d_out)` when the convention is `(d_out, d_in)`.
- Softmax over the wrong dimension.
- Mask applied after the softmax, or with the wrong polarity (`True` meaning "blocked" in one place and "allowed" in another).
- Causal mask built upper-triangular where it should be lower-triangular.
- Dividing by $\sqrt{d}$ where it should be $\sqrt{d_k}$.
- Splitting heads with `view` alone, without moving the head axis.
- RoPE applied to values, to the embeddings, or with dimension $d$ where it should be $d_k$.
- RoPE pairs not re-interleaved correctly after rotation.
- Forgetting the final norm in a pre-norm model.
- Plain Python lists of layers. Use `nn.ModuleList`, or the parameters will not be registered.
- Tables stored as plain attributes. Use `register_buffer` so they follow the model across devices.
- Applying softmax inside the model and then again in the loss.

#### Training

- Targets not shifted by one, or shifted the wrong way.
- Off-by-one in the largest valid start index for a batch.
- Token IDs left as `uint16` when indexing the embedding.
- `np.memmap` opened with the wrong dtype.
- Forgetting `optimizer.zero_grad()`.
- Clipping gradients after the optimizer step, or clipping each tensor separately.
- Learning-rate schedule not applied to the optimizer's parameter groups.
- Bias correction using a step count that starts at 0, which divides by zero.
- Not restoring the optimizer state and iteration when resuming.
- Evaluating with gradients enabled, which wastes memory.
- Comparing losses across different tokenizers or datasets.

#### Generation

- Sampling from the logits of a position other than the last.
- Not truncating the input to the context length.
- Temperature of exactly zero.
- Top-p cutoff that drops the token crossing the threshold, or that can drop every token.

### D. Papers and further reading

**Course**

- Stanford CS336, *Language Modeling from Scratch*: lectures and assignment handouts.

**Tokenization**

- Gage (1994), *A New Algorithm for Data Compression*. The original byte-pair encoding.
- Sennrich, Haddow and Birch (2016), *Neural Machine Translation of Rare Words with Subword Units*. BPE for subword vocabularies.
- Radford et al. (2019), *Language Models are Unsupervised Multitask Learners*. GPT-2 and byte-level BPE.

**Architecture**

- Vaswani et al. (2017), *Attention Is All You Need*.
- Ba, Kiros and Hinton (2016), *Layer Normalization*.
- Zhang and Sennrich (2019), *Root Mean Square Layer Normalization*.
- Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture*. Pre-norm versus post-norm.
- Hendrycks and Gimpel (2016), *Gaussian Error Linear Units*, and Elfwing, Uchibe and Doya (2018), *Sigmoid-Weighted Linear Units for Neural Network Function Approximation*. SiLU.
- Dauphin et al. (2017), *Language Modeling with Gated Convolutional Networks*. Gated linear units.
- Shazeer (2020), *GLU Variants Improve Transformer*. SwiGLU.
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*. RoPE.
- Press and Wolf (2017), *Using the Output Embedding to Improve Language Models*. Weight tying.
- Kazemnejad et al. (2023), *The Impact of Positional Encoding on Length Generalization in Transformers*. Causal models without position encodings.
- Glorot and Bengio (2010), *Understanding the Difficulty of Training Deep Feedforward Neural Networks*. Initialization.

**Optimization**

- Kingma and Ba (2015), *Adam: A Method for Stochastic Optimization*.
- Loshchilov and Hutter (2019), *Decoupled Weight Decay Regularization*. AdamW.
- Loshchilov and Hutter (2017), *SGDR: Stochastic Gradient Descent with Warm Restarts*. Cosine schedules.
- Pascanu, Mikolov and Bengio (2013), *On the Difficulty of Training Recurrent Neural Networks*. Gradient clipping.
- Cohen et al. (2021), *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*.

**Generation**

- Holtzman et al. (2020), *The Curious Case of Neural Text Degeneration*. Nucleus sampling.

**Data**

- Eldan and Li (2023), *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*
- Gokaslan et al. (2019), *OpenWebText Corpus*.
