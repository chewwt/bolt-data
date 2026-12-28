from transformers import (
    PreTrainedTokenizer,
    LlamaTokenizer,
    Qwen2Tokenizer,
    Qwen2TokenizerFast,
)


def preprocess(
    prompt: str,
    solution: str,
    tokenizer: PreTrainedTokenizer,
    max_len=2048,
    system_message: str = "You are a helpful assistant.",
    gen_prefix: str = "",
    force_no_chat_template: bool = False,
    truncate_len: int = None,
):
    """Preprocess text to tokens, with labels to mask input.

    Args:
        prompt (str): query by user
        solution (str): ground truth solution by assistant
        tokenizer (PreTrainedTokenizer):
        max_len (int, optional): Max length of tokens. Defaults to 2048.
        system_message (str, optional): (For models with chat templates only)
            System prompt. Defaults to "You are a helpful assistant.".
        gen_prefix (str, optional): (For models with chat templates only)
            Prefix for generation, after assistant token. To be masked in labels
        force_no_chat_template (bool, optional): Whether to force not using a
            chat template, useful for qwen3 base models. Default to False
        truncate_len (int, optional): Cut the tokenized sample to this many
            tokens. Defaults to None, i.e. no truncation -- note the chat-template
            paths do NOT honour `max_len`, so None really does mean unbounded.
            See `truncate_sample`.
    """

    if tokenizer.chat_template is None or force_no_chat_template:
        sample = preprocess_base(
            prompt,
            solution,
            tokenizer,
            max_len=max_len,
        )
    else:
        # NOTE double check before using
        if isinstance(tokenizer, LlamaTokenizer):
            pp_func = preprocess_llama3_instruct
        elif isinstance(tokenizer, (Qwen2Tokenizer, Qwen2TokenizerFast)):
            pp_func = preprocess_qwen3
        else:
            raise ValueError(f"Unknown tokenizer {type(tokenizer)}")

        sample = pp_func(
            prompt,
            solution,
            tokenizer,
            max_len=max_len,
            system_message=system_message,
            gen_prefix=gen_prefix,
        )

    if truncate_len is not None:
        sample = truncate_sample(sample, truncate_len)

    return sample


def truncate_sample(sample: dict, truncate_len: int) -> dict:
    """Cut a tokenized sample to `truncate_len` tokens, labels included.

    Done here, AFTER labels are built, rather than by passing `truncation=True`
    to `apply_chat_template`. The two are not equivalent: the label scan in
    `preprocess_qwen3` walks the token stream looking for each message's closing
    `<|im_end|>`, so a sample cut before the assistant's closing token makes
    `.index()` raise, the scan exits through its `except ValueError`, and every
    surviving token comes back masked with `ignore_idx`. Such a sample burns
    token budget (`include_num_input_tokens_seen="non_padding"`) while
    contributing nothing to the loss. Cutting after the scan keeps the surviving
    prefix supervised.

    `labels` may already be shorter than `input_ids` (that same early exit);
    slicing a short list is a no-op, and the collator right-pads labels with
    `ignore_idx` to the batch width either way.
    """

    if len(sample["input_ids"]) <= truncate_len:
        return sample

    return {k: v[:truncate_len] for k, v in sample.items()}


def preprocess_qwen3(
    prompt: str,
    solution: str,
    tokenizer: PreTrainedTokenizer,
    max_len=2048,
    system_message: str = "You are a helpful assistant.",
    gen_prefix: str = "",
):
    """Preprocess for Qwen3 chat models.

    One set of user and assistant messages only.

    Args:
        prompt (str): query by user
        solution (str): ground truth solution by assistant
        tokenizer (PreTrainedTokenizer): tokenizer with Qwen3 chat template
        max_len (int, optional): maximum tokenized sequence length. Defaults to 2048.
        system_message (str, optional): system prompt prepended to the conversation. Defaults to "You are a helpful assistant.".
        gen_prefix (str, optional): Prefix for generation, after assistant
            token. To be masked in labels
    """
    ignore_idx = -100

    # # put system message in front
    input_ids = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"{gen_prefix}{solution}"},
        ],
        tokenize=True,
        max_length=max_len,
    )

    end_think_ids = tokenizer("</think>\n\n")["input_ids"]
    m_end_ids = tokenizer("<|im_end|>\n")["input_ids"]

    assistant_id = tokenizer("assistant")["input_ids"][0]

    # generation prefix
    gen_prefix_ids = tokenizer(gen_prefix)["input_ids"]

    # split into messages
    # first system message
    sys_end_i = input_ids.index(m_end_ids[0]) + len(m_end_ids) - 1
    labels = [ignore_idx] * (sys_end_i + 1)

    crop_ids = input_ids[sys_end_i + 1 :]

    try:

        while len(crop_ids) > 1:
            # find next message
            msg_role_id = crop_ids[1]
            msg_end_i = crop_ids.index(m_end_ids[0]) + len(m_end_ids) - 1

            if msg_role_id == assistant_id:
                # mask assistant role token
                end_header_i = (
                    crop_ids.index(end_think_ids[0]) + len(end_think_ids) - 1
                )

                # mask generation prefix too
                end_header_i += len(gen_prefix_ids)

                # mask assistant role id and unmask the rest
                labels += ([ignore_idx] * (end_header_i + 1)) + crop_ids[
                    end_header_i + 1 : msg_end_i + 1
                ]
            else:
                # mask user and system
                labels += [ignore_idx] * (msg_end_i + 1)

            crop_ids = crop_ids[msg_end_i + 1 :]

    except ValueError:
        # end loop when no more headers
        pass

    attention_mask = [True] * len(input_ids)

    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )


def preprocess_llama3_instruct(
    prompt: str,
    solution: str,
    tokenizer: PreTrainedTokenizer,
    max_len=2048,
    system_message: str = "You are a helpful assistant.",
    gen_prefix: str = "",
):
    """Preprocess for llama3 instruct models

    One set of user and assistant messages only.

    Args:
        prompt (str): query by user
        solution (str): ground truth solution by assistant
        tokenizer (PreTrainedTokenizer): tokenizer with Llama 3 chat template
        max_len (int, optional): maximum tokenized sequence length. Defaults to 2048.
        system_message (str, optional): system prompt prepended to the conversation. Defaults to "You are a helpful assistant.".
        gen_prefix (str, optional): Prefix for generation, after assistant
            token. To be masked in labels
    """
    ignore_idx = -100

    # # put system message in front
    input_ids = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"{gen_prefix}{solution}"},
        ],
        tokenize=True,
        max_length=max_len,
    )

    end_header_ids = tokenizer("<|end_header_id|>\n\n")["input_ids"][1:]
    eot_id = tokenizer("<|eot_id|>")["input_ids"][-1]

    assistant_id = tokenizer("assistant")["input_ids"][-1]

    # generation prefix
    gen_prefix_ids = tokenizer(gen_prefix)["input_ids"]

    # split into messages
    # first system message
    sys_end_i = input_ids.index(eot_id)
    labels = [ignore_idx] * (sys_end_i + 1)

    crop_ids = input_ids[sys_end_i + 1 :]

    try:

        while len(crop_ids) > 0:
            # find next message
            msg_role_id = crop_ids[1]
            msg_end_i = crop_ids.index(eot_id)

            if msg_role_id == assistant_id:
                # mask assistant role token
                new_header_i = end_header_i = crop_ids.index(end_header_ids[0])

                # match assistant generation prompt to mask it
                for i in range(1, len(end_header_ids)):
                    if crop_ids[end_header_i + i] == end_header_ids[i]:
                        new_header_i = end_header_i + i

                # mask generation prefix too
                new_header_i += len(gen_prefix_ids)

                end_header_i = new_header_i

                # mask assistant role id and unmask the rest
                labels += ([ignore_idx] * (end_header_i + 1)) + crop_ids[
                    end_header_i + 1 : msg_end_i + 1
                ]
            else:
                # mask user and system
                labels += [ignore_idx] * (msg_end_i + 1)

            crop_ids = crop_ids[msg_end_i + 1 :]

    except ValueError:
        # end loop when no more headers
        pass

    attention_mask = [True] * len(input_ids)

    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )


def preprocess_base(
    prompt: str,
    solution: str,
    tokenizer: PreTrainedTokenizer,
    max_len=2048,
):
    """Preprocess text to tokens, with labels to mask input. For base models
    without chat template.

    Note: only tested on llama models

    Args:
        prompt (str): query by user
        solution (str): ground truth solution by assistant
        tokenizer (PreTrainedTokenizer): tokenizer for the base model
        max_len (int, optional): maximum tokenized sequence length. Defaults to 2048.
    """
    ignore_idx = -100

    # prompt will be truncated if exceed max length
    prompt_ids = tokenizer(prompt, truncation=True, max_length=max_len)[
        "input_ids"
    ]

    target_ids = tokenizer(
        solution, truncation=True, max_length=max_len - len(prompt_ids)
    )["input_ids"]
    
    if tokenizer.bos_token_id is not None and target_ids[0] == tokenizer.bos_token_id:
        # remove bos token
        target_ids = target_ids[1:]

    # add eos token
    target_ids.append(tokenizer.eos_token_id)

    # combine for input ids
    input_ids = prompt_ids + target_ids

    # set labels to mask prompt
    labels = [ignore_idx] * len(prompt_ids) + target_ids

    # attention mask
    attention_mask = [1] * len(labels)

    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
