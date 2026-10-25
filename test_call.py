#!/usr/bin/env python3
# ************************************************************************* #
#                                                                           #
#                                                      :::      ::::::::    #
#  test_call.py                                      :+:      :+:    :+:    #
#                                                  +:+ +:+         +:+      #
#  By: samrazaf <samrazaf@student.42antananari   +#+  +:+       +#+         #
#                                              +#+#+#+#+#+   +#+            #
#  Created: 2026/09/10 10:41:27 by samrazaf        #+#    #+#               #
#  Updated: 2026/10/25 15:59:51 by samrazaf        ###   ########.fr        #
#                                                                           #
# ************************************************************************* #

import pathlib
from typing import Any
import sys
import json
import argparse
import math
from llm_sdk import Small_LLM_Model



def parse_JSON() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="CallMeMaybe",
        description="Translate natural-language prompts into function calls.",
    )

    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="Path to the function definitions JSON file.",
        )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="Path to the prompts JSON file.",
        )
    parser.add_argument(
        "--output",
        default="data/output/function_calls.json",
        help="Path to the output JSON file.",
        )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B",
        help="Model identifier used by the provided llm_sdk.",
        )
    return parser.parse_args()

    #if args.functions_definition:
    #    try:
    #        print(args.functions_definition)
    #        with open(args.functions_definition, 'r', encoding="utf-8") as f:
    #            data = json.load(f)
    #            return data
    #    except json.JSONDecodeError as error:
    #        print(f"WARNING: file must be in 'JSON' format")
    #    except FileNotFoundError as error:
    #        print(f"WARNING: {error}")
    #    except PermissionError as error:
    #        print(f"WARNING: {error}")
#def parsing_definition(args) -> Any:
#    if arg:
#        try:
#            print(arg)
#            with open(arg, 'r', encoding="utf-8") as f:
#                data = json.load(f)
#            return (data)
#        except FileNotFoundError as error:
#            print(f"WARNING: {error}")
#        except json.JSONDecodeError as error:
#            print(f"WARNING: file must be in JSON format")
#        except PermissionError as error:
#            print(f"WARNING: {error}")
#    else:
#        return


def load_json(path: str | pathlib.Path) -> Any:
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: '{path}'")
    try:
        #print(path)
        with open(path, 'r', encoding="utf-8") as f:
            data = json.load(f)
            return data
    except json.JSONDecodeError:
        raise ValueError(f"WARNING: '{path}' must be in 'JSON' format")
    except PermissionError:
        raise PermissionError(f"WARNING: permission denied: '{path}'")
        #if args.functions_definition:


def llm() -> str:
    model = Small_LLM_Model()
    vocab_path = model.get_path_to_vocab_file()
    print(f"chemin: {vocab_path}")

    with open(vocab_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    print(f"Type: {type(raw)}")
    print(f"Taille: {len(raw)}")
    print(list(raw.items())[100:10])



def bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 byte -> printable unicode char mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_vocab(path: str) -> dict[int, str]:
    """Load vocab.json and return {token_id: real text}."""
    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}

    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, int] = json.load(f)

    id_to_text: dict[int, str] = {}
    for token, idx in raw.items():
        data = bytes(byte_decoder[ch] for ch in token if ch in byte_decoder)
        id_to_text[idx] = data.decode("utf-8", errors="replace")
    return id_to_text


def edit_name(user_prompts: str, all_functions: list[dict[str, Any]]) -> str:
    prompts = f"user: {user_prompts}\n"
    for fn in all_functions:
        parameter = ", ".join(
            f"'{name}': '{spec['type']}'" for name, spec in fn['parameters'].items()
        )
        prompts += f"- '{fn['name']}'({parameter}), '{fn['description']}'\n"
    return prompts


def build_prompts_params(user_prompts: str, function_name: str, all_params: dict[str, Any]) -> str:
    return (f"Request: take the parameters in: '{user_prompts}'\n"
            f"function_name: '{function_name}'\n"
            f"type of parameters: {all_params}\n"
            "parameters: ")


def build_prompts_func(user_prompts: str, path: str | pathlib.Path):
    input_functions = load_json(path)
    prompt = (f"Request: {user_prompts}\n"
              f"functions: {edit_name(user_prompts, input_functions)}\n"
              "function name:")
    return prompt


def take_function_name(path: str | pathlib.Path) -> str:
    all_input = load_json(path)
    function_name = [spec['name'] for spec in all_input]
    return function_name


def take_params_type(function_name: str, path: str| pathlib.Path) -> dict[str, str]:
    all_input = load_json(path)
    for function in all_input:
        if function['name'] == function_name:
            params_type = {
                name : type_params['type']
                for name, type_params in function['parameters'].items()
            }
            return params_type
    raise ValueError(f"Function not found: {function_name}")


def generate_function_name(
        prompt: str,
        model: Any,
        path: str | pathlib.Path
    ) -> str:
    ids_prompts = model.encode(prompt).tolist()[0]
    generated = ""
    function_name = take_function_name(path)
    id_to_text = load_vocab(model.get_path_to_vocab_file())

    while generated not in function_name:
        logits = model.get_logits_from_input_ids(ids_prompts)
        best_id = -1
        best_score = -math.inf
        for token_id, string in id_to_text.items():
            if not string or token_id >= len(logits):
                continue
            if not any(n.startswith(generated + string) for n in function_name):
                continue
            if logits[token_id] > best_score:
                best_score = logits[token_id]
                best_id = token_id
        if best_id < 0:
            raise RuntimeError("invalid Token")
        generated += id_to_text[best_id]
        ids_prompts.append(best_id)
    return generated


def is_number_prefix(s: str) -> bool:
    if s in ("", "-"):
        return True
    if s.count(".") > 1 or "-" in s[1:]:
        return False
    return all(c in "0123456789.-" for c in s)


def is_complete_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def generate_params(
        function_name: str,
        prompt: str,
        model: Any,
        path: str | pathlib.Path
    ) -> str:
    ids_prompts = model.encode(prompt).tolist()[0]
    generated = ""
    params = take_params_type(function_name, path)
    params_type = list(params.values())
    id_to_text = load_vocab(model.get_path_to_vocab_file())
    check_params = all(c == "string" for c in params_type) or all(c == "number" for c in params_type)
    if check_params:
        #if check_params[0] == "string":
        if params_type[0] == "number":
            for _ in range(20):
                logits = model.get_logits_from_input_ids(ids_prompts)
                best_id = -1
                best_score = -math.inf
                for token_id, string in id_to_text.items():
                    if not string or token_id >= len(logits):
                        continue
                    is_digit = is_number_prefix(generated + string)
                    is_end = is_complete_number(generated) and string.strip() in ("", ",")
                    if not (is_digit or is_end):
                        continue
                    if logits[token_id] > best_score:
                        best_score = logits[token_id]
                        best_id = token_id
                if best_id < 0:
                    raise RuntimeError("invalid token")
                text = id_to_text[best_id]
                if not is_number_prefix(generated + text):
                    break
                generated += text
                ids_prompts.append(best_id)
            return float(generated)





    #print(logits)

def main() -> None:
    #args = parse_JSON()
    #try:
    #    definitions = load_json(pathlib.Path(args.functions_definition))
    #    prompts = load_json(pathlib.Path(args.input))
    #except BaseException as error:
    #    print(error)
    #    sys.exit(1)

    #names = [fn["name"] for fn in definitions]
    #print(names)
    #print(len(prompts), "prompts")
    model = Small_LLM_Model()
    #id_to_text = load_vocab(model.get_path_to_vocab_file())
    #phrase = "what is the sum of$^ 2 and 3\n"
    #ids = model.encode(phrase).tolist()[0]
    #print(ids)
    #print(id_to_text[ids[0]])
    text = "What is the sum of 265 and 345?"
    #print(f"prompt: {text}")
    prompt_name = build_prompts_func(text, "data/input/functions_definition.json")
    #print(prompt_name)
    function_name = generate_function_name(prompt_name, model, "data/input/functions_definition.json")
    #print(function_name)
    params_type = take_params_type(function_name, "data/input/functions_definition.json")
    #print(list(params_type.values()))
    prompt_params = build_prompts_params(text, function_name, params_type)
    params_value = generate_params(function_name, prompt_params, model, "data/input/functions_definition.json")
    print(params_value)


if __name__ == "__main__":
    #parsing_calling_tests()
    #data_call, data_def = check_arg()
    #for data in data_call:
    #    line = data.keys()
    #    prompt = data.values()
    #    print(line, prompt)
    ##args = check_arg()
    #print(args.functions_definition)
    #print(args.input)
    #print(args.output)
    #try:
    #    data_la = parse_JSON()
    #    data_l = pathlib.Path(data_la.functions_definition)
    #    data = load_json(data_l)
    #    print(data)
    #except BaseException as error:
    #    print(error)
    main()

