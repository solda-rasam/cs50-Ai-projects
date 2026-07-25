import sys
import tensorflow as tf
import numpy as np

# Suppress TensorFlow warning messages
tf.get_logger().setLevel('ERROR')

from transformers import AutoTokenizer, TFBertForMaskedLM

# Pre-trained masked language model
MODEL = "bert-base-uncased"

# Number of layers and heads in the model
K = 12

# Constants for generating attention images
CELL_SIZE = 40
LINE_WIDTH = 1

def main():

    # Check for proper usage
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python mask.py text [directory]")

    # Parse command-line arguments
    text = sys.argv[1]
    directory = sys.argv[2] if len(sys.argv) == 3 else None

    # Tokenize input
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    inputs = tokenizer(text, return_tensors="tf")
    mask_token_index = get_mask_token_index(tokenizer.mask_token_id, inputs)

    if mask_token_index is None:
        sys.exit(f"Input must include mask token {tokenizer.mask_token}.")

    # Use model to process input
    model = TFBertForMaskedLM.from_pretrained(MODEL)
    outputs = model(**inputs, output_attentions=True)

    # Generate predictions
    predictions = outputs.logits[0, mask_token_index]
    top_tokens = tf.math.top_k(predictions, k=5).indices.numpy()
    for token in top_tokens:
        print(text.replace(tokenizer.mask_token, tokenizer.decode([token])))

    # Visualize attentions
    if directory:
        visualize_attentions(inputs.tokens(), outputs.attentions, directory)

def get_mask_token_index(mask_token_id, inputs):
    """
    Given the mask_token_id, and the outputs from a Hugging Face
    tokenizer, return the index of the mask token (0-indexed).
    If the mask token is not present in the inputs, return None.
    """
    input_ids = inputs["input_ids"][0].numpy()
    for index, token_id in enumerate(input_ids):
        if token_id == mask_token_id:
            return index
    return None

def get_color_for_attention_score(attention_score):
    """
    Given an attention_score between 0 and 1, return a tuple of three integers
    representing an RGB color value (from 0 to 255) that scales linearly with
    the attention score.
    """
    gray_value = int(attention_score * 255)
    return (gray_value, gray_value, gray_value)

def visualize_attentions(tokens, attentions, directory):
    """
    Do not modify this function.
    Generates layers and heads attention images.
    """
    # This function is provided in the distribution code to save images
    # It loops through layers and heads and calls generate_attention_image
    import os
    if not os.path.exists(directory):
        os.makedirs(directory)

    for i in range(K):
        for j in range(K):
            attn = attentions[i][0][j].numpy()
            filename = os.path.join(directory, f"Layer_{i + 1}_Head_{j + 1}.png")
            generate_attention_image(tokens, attn, filename)

def generate_attention_image(tokens, attentions, filename):
    """
    Generate an attention image representing the given tokens and attentions.
    """
    from PIL import Image, ImageDraw, ImageFont

    # Create a blank image
    grid_size = len(tokens) * CELL_SIZE
    img = Image.new("RGBA", (grid_size, grid_size), "black")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("assets/fonts/OpenSans-Regular.ttf", 14)

    for i in range(len(tokens)):
        for j in range(len(tokens)):
            # Draw cell background based on attention score
            color = get_color_for_attention_score(attentions[i][j])
            rect = [
                (j * CELL_SIZE, i * CELL_SIZE),
                ((j + 1) * CELL_SIZE - LINE_WIDTH, (i + 1) * CELL_SIZE - LINE_WIDTH)
            ]
            draw.rectangle(rect, fill=color)

    # Save the image
    img.save(filename)

if __name__ == "__main__":
    main()
