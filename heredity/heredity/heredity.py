import csv
import itertools
import sys

PROBS = {

    # Unconditional probabilities for having a gene
    "gene": {
        2: 0.01,
        1: 0.03,
        0: 0.96
    },

    "trait": {

        # Probability of trait given 2 copies of gene
        2: {
            True: 0.65,
            False: 0.35
        },

        # Probability of trait given 1 copy of gene
        1: {
            True: 0.56,
            False: 0.44
        },

        # Probability of trait given 0 copies of gene
        0: {
            True: 0.01,
            False: 0.99
        }
    },

    # Mutation probability
    "mutation": 0.01
}

def main():

    # Check for proper usage
    if len(sys.argv) != 2:
        sys.exit("Usage: python heredity.py data.csv")

    people = load_data(sys.argv[1])

    # Keep track of gene and trait probabilities for each person
    probabilities = {
        person: {
            "gene": {2: 0, 1: 0, 0: 0},
            "trait": {True: 0, False: 0}
        }
        for person in people
    }

    # Loop over all possible combinations of persons and genes
    names = set(people)
    for have_trait in powerset(names):

        # Check if current set of trait persons violates known data
        fails_evidence = False
        for person in names:
            if people[person]["trait"] is not None and people[person]["trait"] != (person in have_trait):
                fails_evidence = True
                break
        if fails_evidence:
            continue

        # Loop over all combinations of who has how many copies of the gene
        for one_gene in powerset(names):
            for two_genes in powerset(names - one_gene):

                # Update probabilities with new joint probability
                p = joint_probability(people, one_gene, two_genes, have_trait)
                update(probabilities, one_gene, two_genes, have_trait, p)

    # Ensure probabilities sum to 1
    normalize(probabilities)

    # Print results
    for person in people:
        print(f"{person}:")
        for field in probabilities[person]:
            print(f"  {field.capitalize()}:")
            for value in probabilities[person][field]:
                p = probabilities[person][field][value]
                print(f"    {value}: {p:.4f}")

def load_data(filename):
    """
    Load gene and trait data from a file into a dictionary.
    File assumed to be a CSV containing fields name, mother, father, trait.
    """
    data = dict()
    with open(filename) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["name"]
            data[name] = {
                "name": name,
                "mother": row["mother"] if row["mother"] else None,
                "father": row["father"] if row["father"] else None,
                "trait": (True if row["trait"] == "1" else
                          False if row["trait"] == "0" else None)
            }
    return data

def powerset(s):
    """
    Return a list of all possible subsets of set s.
    """
    s = list(s)
    return [
        set(s for s, bit in zip(s, bits) if bit)
        for bits in itertools.product([0, 1], repeat=len(s))
    ]

def joint_probability(people, one_gene, two_genes, have_trait):
    """
    Compute the joint probability of all people having a specific genetic value
    and trait.
    """
    joint_prob = 1

    for person in people:
        if person in two_genes:
            person_genes = 2
        elif person in one_gene:
            person_genes = 1
        else:
            person_genes = 0

        person_trait = person in have_trait

        mother = people[person]["mother"]
        father = people[person]["father"]

        if not mother and not father:
            gene_prob = PROBS["gene"][person_genes]
        else:
            def parent_pass_prob(parent):
                if parent in two_genes:
                    return 1 - PROBS["mutation"]
                elif parent in one_gene:
                    return 0.5
                else:
                    return PROBS["mutation"]

            prob_mom_passes = parent_pass_prob(mother)
            prob_dad_passes = parent_pass_prob(father)

            if person_genes == 2:
                gene_prob = prob_mom_passes * prob_dad_passes
            elif person_genes == 1:
                gene_prob = (prob_mom_passes * (1 - prob_dad_passes)) + ((1 - prob_mom_passes) * prob_dad_passes)
            else:
                gene_prob = (1 - prob_mom_passes) * (1 - prob_dad_passes)

        trait_prob = PROBS["trait"][person_genes][person_trait]
        joint_prob *= gene_prob * trait_prob

    return joint_prob

def update(probabilities, one_gene, two_genes, have_trait, p):
    """
    Add a newly computed joint probability to `probabilities`.
    """
    for person in probabilities:
        if person in two_genes:
            person_genes = 2
        elif person in one_gene:
            person_genes = 1
        else:
            person_genes = 0

        person_trait = person in have_trait

        probabilities[person]["gene"][person_genes] += p
        probabilities[person]["trait"][person_trait] += p

def normalize(probabilities):
    """
    Normalize `probabilities` so that each distribution sums to 1.
    """
    for person in probabilities:
        gene_sum = sum(probabilities[person]["gene"].values())
        if gene_sum > 0:
            for g in probabilities[person]["gene"]:
                probabilities[person]["gene"][g] /= gene_sum

        trait_sum = sum(probabilities[person]["trait"].values())
        if trait_sum > 0:
            for t in probabilities[person]["trait"]:
                probabilities[person]["trait"][t] /= trait_sum

if __name__ == "__main__":
    main()
