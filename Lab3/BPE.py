import re,collections
def get_stats(vocab):
    # defaultdict生成字典,默认值为0的字典,访问不存在的key会直接创建
    pairs = collections.defaultdict(int)
    for word,freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols)-1):
            pairs[symbols[i],symbols[i+1]]+=freq
    return pairs        

def merge_vocab(pair,v_in):
    v_out = {}
    # escape对字符串进行转义
    bigram = re.escape(' '.join(pair))
    # compile对正则表达式编译成一个字符对象,后续可以接着使用
    p = re.compile(r'(?<!\S)'+bigram+r'(?!\S)')
    for word in v_in:
        # sub用新字符串替换掉所有匹配到的部分,这里的word是'h u g </w>',pair是'u','g'
        w_out = p.sub(''.join(pair),word)
        v_out[w_out] = v_in[word]
    return v_out

# 准备语料库，每个词末尾加上</w>表示结束，并切分好字符
vocab = {'h u g </w>': 1, 'p u g </w>': 1, 'p u n </w>': 1, 'b u n </w>': 1}
num_merges = 4 # 设置合并次数

for i in range(num_merges):
    pairs = get_stats(vocab)
    if not pairs:
        break
    # 从所有词元对中，找出频次最高的那一个
    best = max(pairs,key=pairs.get)
    vocab = merge_vocab(best,vocab)
    print(f"第{i+1}次合并: {best} -> {''.join(best)}")
    print(f"新词表（部分）: {list(vocab.keys())}")
    print("-" * 20)
