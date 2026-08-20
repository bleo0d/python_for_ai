import os

import torch
from diffusers import StableDiffusionPipeline


MODEL_ID = "runwayml/stable-diffusion-v1-5"


def setup_device():


    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def load_model(device):


    print("Loading model...")

    if device == "cpu":
        dtype = torch.float32
    else:
        dtype = torch.float16

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype
    )

    pipe = pipe.to(device)


    if device == "cuda":
        pipe.enable_attention_slicing()

    return pipe


def generate_image(
    pipe,
    prompt,
    negative_prompt="",
    num_steps=20,
    guidance_scale=7.5
):


    print(f"Generating image...")
    print(f"Prompt: {prompt}")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale
    )

    return result.images[0]


def save_image(image, filename):


    image.save(filename)

    print(f"Saved: {filename}")


def show_image(image):


    image.show()


def main():

    device = setup_device()

    print(f"Using device: {device}")

    pipe = load_model(device)

    prompts = [
        "A vast futuristic city seen through the eyes of an artificial intelligence, humanity and technology evolving together, towering crystalline skyscrapers, autonomous flying vehicles, holographic interfaces floating in the air, intelligent robots walking among humans, neural networks visualized as glowing streams of light connecting every building, a massive AI consciousness observing the world from above, glimpses of possible futures reflected in transparent holographic layers, space elevators reaching toward the stars, distant megastructures orbiting Earth, renewable energy illuminating the planet, breathtaking scale, mysterious and visionary atmosphere, surrealism, cinematic composition, dramatic volumetric lighting, ultra-detailed, photorealistic, futuristic science fiction, sense of wonder, hope and uncertainty"
    ]

    negative_prompt = (
        "blurry, bad quality, distorted, ugly, "
        "deformed, low resolution"
    )

    for i, prompt in enumerate(prompts):

        try:

            image = generate_image(
                pipe=pipe,
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_steps=20,
                guidance_scale=7.5
            )

            filename = f"generated_image_{i + 1}.png"

            save_image(
                image,
                filename
            )

            show_image(image)

        except Exception as e:

            print(f"Error generating image: {e}")


if __name__ == "__main__":
    main()