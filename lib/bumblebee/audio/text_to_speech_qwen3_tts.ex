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
  """
  def prompt(%Qwen3TTS{} = spec, input_ids, instruct_ids, language) do
    none = List.duplicate(-1, spec.num_code_groups)
    first = fn code -> [code | tl(none)] end

    instruct_rows = Enum.map(instruct_ids || [], &{&1, none})
    {role, rest} = Enum.split(input_ids, 3)
    text = Enum.drop(rest, -5)
    role_rows = Enum.map(role, &{&1, none})

    prefix =
      case language do
        nil ->
          [
            spec.codec_no_think_token_id,
            spec.codec_think_bos_token_id,
            spec.codec_think_eos_token_id
          ]

        language ->
          [
            spec.codec_think_token_id,
            spec.codec_think_bos_token_id,
            Map.fetch!(spec.codec_language_ids, language),
            spec.codec_think_eos_token_id
          ]
      end

    pads = List.duplicate(spec.tts_pad_token_id, length(prefix))

    codec_rows =
      Enum.zip(
        pads ++ [spec.tts_bos_token_id],
        Enum.map(prefix ++ [spec.codec_pad_token_id], first)
      )

    text_rows =
      Enum.map(text ++ [spec.tts_eos_token_id], &{&1, first.(spec.codec_pad_token_id)})

    rows =
      instruct_rows ++
        role_rows ++
        codec_rows ++ text_rows ++ [{spec.tts_pad_token_id, first.(spec.codec_bos_token_id)}]

    {text_ids, codec_ids} = Enum.unzip(rows)
    {Nx.tensor([text_ids]), Nx.tensor([codec_ids])}
  end

  @doc """
  Generates frames of audio codes from a prompt built by `prompt/4`.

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
  def generate(talker, code_predictor, text_ids, codec_ids, opts \\ []) do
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

    max_new_tokens = opts[:max_new_tokens]
    {_, prompt_length} = Nx.shape(text_ids)
    # Rounded up, so prompts of different lengths share the compiled one-position step
    cache_length = round_up(prompt_length + max_new_tokens, @cache_bucket)

    inputs = %{
      "text_ids" => text_ids,
      "codec_ids" => codec_ids,
      "attention_mask" => Nx.broadcast(1, text_ids),
      "position_ids" => Nx.iota({1, prompt_length}, axis: 1),
      "cache" => Qwen3TTS.init_cache(spec, 1, cache_length, %{})
    }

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
          inputs = next_inputs(state.inputs, frame, outputs.cache, spec)
          if opts[:on_frame], do: opts[:on_frame].(index)
          {:cont, %{inputs: inputs, seen: seen, key: key, frames: [frame | state.frames]}}
        end
      end)

    case state.frames do
      [] -> Nx.broadcast(0, {0, spec.num_code_groups})
      frames -> frames |> Enum.reverse() |> Nx.stack()
    end
  end

  defp next_inputs(inputs, frame, cache, spec) do
    position_ids = inputs["position_ids"]
    {_, length} = Nx.shape(position_ids)

    %{
      "text_ids" => Nx.tensor([[spec.tts_pad_token_id]]),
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
