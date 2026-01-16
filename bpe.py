import regex as re
import pickle

# exact regex borrowed from https://www.fast.ai/posts/2025-10-16-karpathy-tokenizers
gpt2_pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
gpt4_pat = re.compile(r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{2,}|[^\r\n\p{L}\p{N}]?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")

class BPETokenizer:
    def __init__(self):
        self.merges = {}

    def train(self, corpus, vocab_size, min_pair_count=3):
        chunks = [list(c.encode('utf-8')) for c in gpt4_pat.findall(corpus)]
        for i in range(vocab_size - 256):
            # find most common pairs
            pairs = {}
            for chunk in chunks:
                for p in zip(chunk, chunk[1:]):
                    pairs[p] = pairs.get(p, 0) + 1
            
            # merge the most common pair
            mcp = max(pairs.items(), key=lambda p: p[1])
            # if there are less than min_pair_count such pairs then stop bpe here only
            if (mcp[1] < min_pair_count): break

            print(f'{i}. merging pair {mcp[0]} with count {mcp[1]}')
            id = 256 + i
            self.merges[mcp[0]] = id
            # apply merge in all chunks
            for j, c in enumerate(chunks):
                for k, p in enumerate(zip(c, c[1:])):
                    if p == mcp[0]:
                        chunks[j] = c[:k] + [id] + c[k+2:]
        print(self.merges)
    
    def vocab_size(self):
        return 256 + len(self.merges)

    
    def save_merges(self, filename):
        with open(filename, 'wb+') as f:
            pickle.dump(self.merges, f)
    
    def load_merges(self, filename):
        with open(filename, 'rb') as f:
            self.merges = pickle.load(f)
    
    def encode(self, text):
        bytes = list(text.encode('utf-8'))
        i = 0
        while i < len(bytes) - 1:
            p = bytes[i], bytes[i+1]
            if (p) in self.merges:
                bytes[i] = self.merges[p]
                bytes.pop(i+1)
                continue
            i += 1
        return bytes
    
    def decode(self, enc: list[int]):
        items = list(self.merges.items())
        items.reverse()
        i = 0
        while i < len(enc):
            replaced_byte = False
            for p, idx in items:
                if (enc[i] != idx): continue
                enc[i] = p[0]
                enc.insert(i+1, p[1])
                replaced_byte = True
            if not replaced_byte:
                i += 1
        return bytes(enc).decode('utf-8')



if __name__ == '__main__':
    with open('texts/christie/combined_cleaned.txt') as f:
        corpus = f.read()
    t = BPETokenizer()
    # LIMIT = 50000
    # t.train(corpus, 1000, 100)
    # t.save_merges('bpe_merges.pkl')
    # print('ENCODED')
    t.load_merges('bpe_merges.pkl')
    enc = t.encode(corpus[:200])
    print(f'original len: 200, tokenised len: {len(enc)}')
    dec = t.decode(enc)

    print('ORIGINAL:')
    print(corpus[:200])
    print('DECODED:')
    print(dec)