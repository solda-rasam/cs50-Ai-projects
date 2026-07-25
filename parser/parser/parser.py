import nltk
import sys

TERMINALS = """
Adj -> "black" | "white" | "first" | "one" | "market"
Adv -> "sadly" | "quickly"
Conj -> "and" | "until"
Det -> "a" | "an" | "his" | "my" | "the"
N -> "armchair" | "companion" | "day" | "door" | "hand" | "he" | "him" | "his"
N -> "house" | "litmus" | "market" | "meat" | "paint" | "painting" | "pears"
N -> "pete" | "recipe" | "saw" | "shoes" | "time" | "yesterday"
P -> "at" | "before" | "in" | "of" | "on" | "to"
V -> "arrived" | "came" | "chuckled" | "had" | "lit" | "said" | "sat"
V -> "saw" | "smiled" | "tell" | "were"
"""

NONTERMINALS = """
S -> NP VP | S Conj S | S Conj VP
NP -> N | Det NP | Adj NP | NP P NP | NP Adv | Adv NP
VP -> V | V NP | VP P NP | VP Adv | Adv VP
"""

def main():

    # Check for proper usage
    if len(sys.argv) not in [1, 2]:
        sys.exit("Usage: python parser.py [filename]")

    # If a filename is provided, read sentences from that file
    if len(sys.argv) == 2:
        with open(sys.argv[1]) as f:
            s = f.read()

    # Otherwise, prompt user for input
    else:
        s = input("Sentence: ")

    # Convert input into list of words
    s = s.strip()
    if not s:
        return

    # Process sentence and determine chunk structures
    grammar = nltk.CFG.fromstring(TERMINALS + NONTERMINALS)
    chart_parser = nltk.ChartParser(grammar)

    # Tokenize sentence
    try:
        words = preprocess(s)
    except ValueError:
        print("No valid words to parse.")
        return

    # Attempt to parse sentence
    trees = list(chart_parser.parse(words))
    if not trees:
        print("Could not parse sentence.")
        return

    # Print each tree with noun phrase chunks
    for tree in trees:
        tree.pretty_print()

        print("Noun Phrase Chunks")
        for np in np_chunk(tree):
            print(" ".join(np.flatten()))

def preprocess(sentence):
    """
    Convert `sentence` to a list of its words in lowercase, and remove any
    punctuation. Only words containing at least one alphabetic character
    should be returned.
    """
    tokens = nltk.word_tokenize(sentence.lower())
    words = []

    for token in tokens:
        if any(c.isalpha() for c in token):
            words.append(token)

    return words

def np_chunk(tree):
    """
    Return a list of all noun phrase chunks in the sentence tree.
    A noun phrase chunk is defined as any subtree of the original tree
    whose label is "NP" that does not itself contain any other
    noun phrases as subtrees.
    """
    chunks = []

    for subtree in tree.subtrees():
        if subtree.label() == "NP":
            contains_other_np = False
            for sub_sub in subtree.subtrees():
                if sub_sub != subtree and sub_sub.label() == "NP":
                    contains_other_np = True
                    break

            if not contains_other_np:
                chunks.append(subtree)

    return chunks

if __name__ == "__main__":
    main()
