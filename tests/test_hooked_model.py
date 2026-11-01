from src.models.hooked_model import HookedModel


def test_hooked_model_initialization():
    model_id = "hf-internal-testing/tiny-random-gpt2"

    model = HookedModel(model_id, device="cuda", dtype="float32")

    assert len(model.layers) > 0, "Model should have at least one transformer layer."

    captured = []

    def steer_hook(module, input, output):
        hidden_states = output[0] if isinstance(output, tuple) else output
        captured.append(hidden_states.shape)
        modified_output = hidden_states + 0.1
        if isinstance(output, tuple):
            return (modified_output,) + output[1:]
        else:
            return modified_output

    target_layer = 0
    handles = model.add_hook(target_layer, steer_hook)

    assert len(model.active_hooks) > 0, (
        "Active hooks should not be empty after adding a hook."
    )

    prompts = ["Hello, how are you?", "What is the weather like today?"]
    formatted_prompts = [f"{prompt}" for prompt in prompts]

    completions = model.generate(formatted_prompts, max_new_tokens=5, batch_size=2)
    assert len(completions) == len(prompts), (
        "Number of completions should match number of prompts."
    )
    assert len(captured) > 0, "The hook should have captured some hidden states."

    print(f"-> Hook bắt thành công tensor với shape: {captured[0]}")
    print(f"-> Generated outputs: {completions}")

    model.remove_hooks()
    print("-> Hooks đã được gỡ bỏ thành công.")


if __name__ == "__main__":
    test_hooked_model_initialization()
