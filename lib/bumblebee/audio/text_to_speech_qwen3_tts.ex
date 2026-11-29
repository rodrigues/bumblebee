defmodule Bumblebee.Audio.TextToSpeechQwen3TTS do
  @moduledoc false

  import Nx.Defn

  alias Bumblebee.Audio.Qwen3TTS

  # The talker never predicts the last 1024 codes of its vocabulary, the special ones, except
  # the end of speech
  @special_codes 1024

  # The end of speech is suppressed until this many frames are generated
  @min_frames 2

  @cache_bucket 256

  @doc """
  Builds the talker's prompt for speaking a text in a designed voice.

  `input_ids` are the tokens of
  `"<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n"` and
  `instruct_ids` the tokens of `"<|im_start|>user\\n{instruct}<|im_end|>\\n"`, or
  `nil` without an instruction. `language` is a key of the spec's
  `:codec_language_ids`, or `nil` to let the model choose.

  The whole text is in the prompt, so generation adds only the text
  padding token to each frame.

  Returns a map with the talker's `:inputs` and the `:trailing_text_ids`
  that generation adds to the frames, for `generate/4`.
  """
  def prompt(%Qwen3TTS{} = spec, input_ids, instruct_ids, language) do
    none = none(spec)
    instruct_rows = Enum.map(instruct_ids || [], &{&1, none})
    {role_rows, text} = split_text(input_ids, none)

    text_rows =
      Enum.map(text ++ [spec.tts_eos_token_id], &{&1, first(spec, spec.codec_pad_token_id)})

    rows =
      instruct_rows ++
        role_rows ++
        codec_rows(spec, language, false) ++
        text_rows ++ [{spec.tts_pad_token_id, first(spec, spec.codec_bos_token_id)}]

    {text_ids, codec_ids} = Enum.unzip(rows)

    %{
      inputs: %{"text_ids" => Nx.tensor([text_ids]), "codec_ids" => Nx.tensor([codec_ids])},
      trailing_text_ids: []
    }
  end

  @doc """
  Builds the talker's prompt for speaking a text in a cloned voice, with
  a checkpoint that clones voices.

  `input_ids` and `language` are as for `prompt/4`. `speaker_embedding`
  is the recording's `{hidden_size}` embedding from the speaker encoder.

  As qwen-tts does by default when cloning, the text is not all in the
  prompt: generation adds one of its tokens to each frame, then the text
  padding token.

  Returns a map as `prompt/4` does.

  ## Options

    * `:reference` - `{ref_ids, ref_codes}` to clone the voice fully,
      where `ref_ids` are the tokens of
      `"<|im_start|>assistant\\n{transcript}<|im_end|>\\n"` for the
      recording's transcript, and `ref_codes` the recording's
      `{num_frames, num_code_groups}` codes from the speech tokenizer's
      encoder. Generation then continues the recording, so its frames
      are best decoded after the recording's own, cutting that part of
      the waveform off, as qwen-tts does. Without it, only the speaker
      embedding carries the voice

  """
  def clone_prompt(%Qwen3TTS{} = spec, input_ids, language, speaker_embedding, opts \\ []) do
    opts = Keyword.validate!(opts, [:reference])
    none = none(spec)
    {role_rows, text} = split_text(input_ids, none)
    prefix_rows = role_rows ++ codec_rows(spec, language, true)

    {rows, trailing_text_ids} =
      case opts[:reference] do
        nil ->
          [first_token | rest] = text

          {prefix_rows ++ [{first_token, first(spec, spec.codec_bos_token_id)}],
           rest ++ [spec.tts_eos_token_id]}

        {ref_ids, ref_codes} ->
          ref_text = ref_ids |> Enum.drop(3) |> Enum.drop(-2)
          {icl_rows, trailing} = icl_rows(spec, ref_text ++ text, Nx.to_list(ref_codes))
          {prefix_rows ++ icl_rows, trailing}
      end

    {text_ids, codec_ids} = Enum.unzip(rows)
    speaker_position = length(role_rows) + length(codec_prefix(spec, language))
    speaker_mask = Enum.map(0..(length(rows) - 1), &if(&1 == speaker_position, do: 1, else: 0))

    %{
      inputs: %{
        "text_ids" => Nx.tensor([text_ids]),
        "codec_ids" => Nx.tensor([codec_ids]),
        "speaker_embedding" => Nx.new_axis(speaker_embedding, 0),
        "speaker_mask" => Nx.tensor([speaker_mask])
      },
      trailing_text_ids: trailing_text_ids
    }
  end

  # The text and the end of text beside the start of speech and the recording's frames; the
  # longer of the two is cut to the other's length, and the text left goes to generation
  defp icl_rows(spec, text, ref_codes) do
    text = text ++ [spec.tts_eos_token_id]
    codes = [first(spec, spec.codec_bos_token_id) | ref_codes]
    {text_length, codes_length} = {length(text), length(codes)}

    if text_length > codes_length do
      {in_prompt, trailing} = Enum.split(text, codes_length)
      {Enum.zip(in_prompt, codes), trailing}
    else
      padded = text ++ List.duplicate(spec.tts_pad_token_id, codes_length - text_length)
      {Enum.zip(padded, codes), []}
    end
  end

  defp none(spec), do: List.duplicate(-1, spec.num_code_groups)

  defp first(spec, code), do: [code | tl(none(spec))]

  # The role's three tokens, and the text without the five tokens that close the turn
  defp split_text(input_ids, none) do
    {role, rest} = Enum.split(input_ids, 3)
    {Enum.map(role, &{&1, none}), Enum.drop(rest, -5)}
  end

  defp codec_prefix(spec, nil) do
    [spec.codec_no_think_token_id, spec.codec_think_bos_token_id, spec.codec_think_eos_token_id]
  end

  defp codec_prefix(spec, language) do
    [
      spec.codec_think_token_id,
      spec.codec_think_bos_token_id,
      Map.fetch!(spec.codec_language_ids, language),
      spec.codec_think_eos_token_id
    ]
  end

  # The language, then the speaker's place when cloning, beside text padding, then the start of
  # text beside codec padding
  defp codec_rows(spec, language, speaker?) do
    prefix = codec_prefix(spec, language)
    codes = Enum.map(prefix, &first(spec, &1)) ++ if(speaker?, do: [none(spec)], else: [])
    pads = List.duplicate(spec.tts_pad_token_id, length(codes))

    Enum.zip(pads, codes) ++ [{spec.tts_bos_token_id, first(spec, spec.codec_pad_token_id)}]
  end

  @doc """
  Generates frames of audio codes from a prompt built by `prompt/4` or
  `clone_prompt/5`.

  Returns a `{num_frames, num_code_groups}` tensor without the end of
  speech.

  ## Options

    * `:max_new_tokens` - the maximum number of frames. Defaults to `2048`

    * `:repetition_penalty` - the penalty on first codes already
      generated. Defaults to `1.05`

    * `:strategy` - `:greedy` or `{:sampling, top_k: k, temperature: t}`,
      for the first code of each frame. Defaults to
      `{:sampling, top_k: 50, temperature: 0.9}`

    * `:code_predictor_strategy` - the same, for the other codes.
      Defaults to the value of `:strategy`

    * `:seed` - the random seed for sampling. Defaults to `0`

    * `:on_frame` - a function called with the number of frames
      generated so far, after each frame, such as to show progress

    * `:compiler` - the compiler for the models, such as `EXLA`

  """
  def generate(talker, code_predictor, prompt, opts \\ []) do
    opts =
      Keyword.validate!(opts, [
        :compiler,
        :code_predictor_strategy,
        :on_frame,
        max_new_tokens: 2048,
        repetition_penalty: 1.05,
        strategy: {:sampling, top_k: 50, temperature: 0.9},
        seed: 0
      ])

    %{model: talker_model, params: talker_params, spec: spec} = talker
    %{model: predictor_model, params: predictor_params} = code_predictor

    {_, talker_predict} = Axon.build(talker_model)
    {_, predictor_predict} = Axon.build(predictor_model)

    step_opts = [
      predictor_predict: predictor_predict,
      strategy: strategy(opts[:strategy]),
      predictor_strategy: strategy(opts[:code_predictor_strategy] || opts[:strategy]),
      repetition_penalty: opts[:repetition_penalty],
      num_code_groups: spec.num_code_groups,
      vocab_size: spec.vocab_size,
      eos_token_id: spec.codec_eos_token_id
    ]

    jit_opts = if opts[:compiler], do: [compiler: opts[:compiler]], else: []
    talker_step = Nx.Defn.jit(talker_predict, jit_opts)
    frame_step = Nx.Defn.jit(&frame_step(&1, &2, &3, &4, &5, &6, step_opts), jit_opts)

    %{inputs: prompt_inputs, trailing_text_ids: trailing_text_ids} = prompt
    max_new_tokens = opts[:max_new_tokens]
    {_, prompt_length} = Nx.shape(prompt_inputs["text_ids"])
    # Rounded up, so prompts of different lengths share the compiled one-position step
    cache_length = round_up(prompt_length + max_new_tokens, @cache_bucket)

    inputs =
      Map.merge(prompt_inputs, %{
        "attention_mask" => Nx.broadcast(1, {1, prompt_length}),
        "position_ids" => Nx.iota({1, prompt_length}, axis: 1),
        "cache" => Qwen3TTS.init_cache(spec, 1, cache_length, %{})
      })

    trailing_text_ids = List.to_tuple(trailing_text_ids)

    state = %{
      inputs: inputs,
      seen: Nx.broadcast(Nx.tensor(0, type: :u8), {spec.vocab_size}),
      key: Nx.Random.key(opts[:seed]),
      frames: []
    }

    state =
      Enum.reduce_while(1..max_new_tokens//1, state, fn index, state ->
        allow_eos = Nx.tensor(if(index > @min_frames, do: 1, else: 0), type: :u8)

        outputs = talker_step.(talker_params, state.inputs)

        {_, length, _} = Nx.shape(outputs.logits)
        logits = outputs.logits[[0, length - 1]]
        hidden_state = outputs.hidden_state[[.., length - 1]]

        {first, frame, seen, key} =
          frame_step.(predictor_params, logits, hidden_state, state.seen, state.key, allow_eos)

        if Nx.to_number(first) == spec.codec_eos_token_id do
          {:halt, state}
        else
          text_id = elem_or(trailing_text_ids, index - 1, spec.tts_pad_token_id)
          inputs = next_inputs(state.inputs, text_id, frame, outputs.cache, spec)
          if opts[:on_frame], do: opts[:on_frame].(index)
          {:cont, %{inputs: inputs, seen: seen, key: key, frames: [frame | state.frames]}}
        end
      end)

    case state.frames do
      [] -> Nx.broadcast(0, {0, spec.num_code_groups})
      frames -> frames |> Enum.reverse() |> Nx.stack()
    end
  end

  defp elem_or(tuple, index, _default) when index < tuple_size(tuple), do: elem(tuple, index)
  defp elem_or(_tuple, _index, default), do: default

  defp next_inputs(inputs, text_id, frame, cache, spec) do
    position_ids = inputs["position_ids"]
    {_, length} = Nx.shape(position_ids)

    %{
      "text_ids" => Nx.tensor([[text_id]]),
      "codec_ids" => Nx.reshape(frame, {1, 1, spec.num_code_groups}),
      "attention_mask" => Nx.tensor([[1]]),
      "position_ids" => Nx.add(position_ids[[.., (length - 1)..(length - 1)//1]], 1),
      "cache" => cache
    }
  end

  defp round_up(value, multiple), do: div(value + multiple - 1, multiple) * multiple

  # From the talker's outputs, the frame: its first code, then the code predictor's
  defnp frame_step(predictor_params, logits, hidden_state, seen, key, allow_eos, opts \\ []) do
    num_code_groups = opts[:num_code_groups]

    logits = talker_logits(logits, seen, allow_eos, opts)
    {uniform, key} = frame_uniform(key, opts)
    first = choose(logits, uniform[0], opts[:strategy])

    frame = Nx.broadcast(Nx.tensor(0, type: Nx.type(first)), {num_code_groups})
    frame = Nx.indexed_put(frame, Nx.tensor([[0]]), Nx.reshape(first, {1}))
    frame = predict_codes(frame, uniform, hidden_state, predictor_params, opts)

    seen = Nx.indexed_put(seen, Nx.reshape(first, {1, 1}), Nx.tensor([1], type: :u8))
    {first, frame, seen, key}
  end

  # Unrolled rather than a while loop, so the whole frame is one straight graph; the code
  # predictor reads the whole frame each time, and being causal, the codes not chosen yet do
  # not change the logits of the codebook being chosen
  deftransformp predict_codes(frame, uniform, hidden_state, predictor_params, opts) do
    num_code_groups = opts[:num_code_groups]

    Enum.reduce(1..(num_code_groups - 1)//1, frame, fn group, frame ->
      %{logits: logits} =
        opts[:predictor_predict].(predictor_params, %{
          "hidden_state" => hidden_state,
          "codec_ids" => Nx.new_axis(frame[0..(num_code_groups - 2)//1], 0)
        })

      code = choose(logits[[0, group - 1]], uniform[group], opts[:predictor_strategy])
      Nx.indexed_put(frame, Nx.tensor([[group]]), Nx.reshape(code, {1}))
    end)
  end

  # Every random number the frame needs, one row for each codebook, drawn at once because each
  # draw costs about 5 ms on EMLX
  deftransformp frame_uniform(key, opts) do
    top_ks =
      for {:sampling, sampling} <- [opts[:strategy], opts[:predictor_strategy]],
          do: sampling[:top_k]

    size = Enum.max([1 | top_ks])
    Nx.Random.uniform(key, 1.0e-10, 1.0, shape: {opts[:num_code_groups], size})
  end

  defnp talker_logits(logits, seen, allow_eos, opts \\ []) do
    penalty = opts[:repetition_penalty]
    penalized = Nx.select(logits < 0, logits * penalty, logits / penalty)
    logits = Nx.select(seen, penalized, logits)

    iota = Nx.iota({opts[:vocab_size]})
    eos = iota == opts[:eos_token_id]
    special = iota >= opts[:vocab_size] - @special_codes
    suppressed = (special and not eos) or (eos and not allow_eos)
    Nx.select(suppressed, Nx.Constants.neg_infinity(Nx.type(logits)), logits)
  end

  defp strategy(:greedy), do: :greedy

  defp strategy({:sampling, opts}) do
    {:sampling, Keyword.validate!(opts, top_k: 50, temperature: 1.0)}
  end

  deftransformp choose(logits, uniform, strategy) do
    case strategy do
      :greedy -> Nx.argmax(logits)
      {:sampling, opts} -> sample(logits, uniform, opts)
    end
  end

  # Draws from the softmax of the top logits by the Gumbel-max trick: the argmax of the logits
  # plus -log(-log(u)) noise is distributed as the softmax
  defnp sample(logits, uniform, opts \\ []) do
    top_k = opts[:top_k]
    {top_logits, top_indices} = Nx.top_k(logits, k: top_k)
    gumbel = -Nx.log(-Nx.log(uniform[0..(top_k - 1)]))
    Nx.take(top_indices, Nx.argmax(top_logits / opts[:temperature] + gumbel))
  end
end
