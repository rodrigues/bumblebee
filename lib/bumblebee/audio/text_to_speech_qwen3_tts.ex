defmodule Bumblebee.Audio.TextToSpeechQwen3TTS do
  @moduledoc false

  import Nx.Defn

  alias Bumblebee.Audio.Qwen3TTS

  # The talker never predicts the last 1024 codes of its vocabulary, the special ones, except
  # the end of speech
  @special_codes 1024

  # The end of speech is suppressed until this many frames are generated
  @min_frames 2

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

    * `:compiler` - the compiler for the models, such as `EXLA`

  """
  def generate(talker, code_predictor, text_ids, codec_ids, opts \\ []) do
    opts =
      Keyword.validate!(opts, [
        :compiler,
        :code_predictor_strategy,
        max_new_tokens: 2048,
        repetition_penalty: 1.05,
        strategy: {:sampling, top_k: 50, temperature: 0.9},
        seed: 0
      ])

    %{model: talker_model, params: talker_params, spec: spec} = talker
    %{model: predictor_model, params: predictor_params} = code_predictor

    build_opts = if opts[:compiler], do: [compiler: opts[:compiler]], else: []
    {_, talker_predict} = Axon.build(talker_model, build_opts)
    {_, predictor_predict} = Axon.build(predictor_model, build_opts)

    max_new_tokens = opts[:max_new_tokens]
    strategy = chooser(opts[:strategy], build_opts)
    predictor_strategy = chooser(opts[:code_predictor_strategy] || opts[:strategy], build_opts)
    {_, prompt_length} = Nx.shape(text_ids)

    cache = Qwen3TTS.init_cache(spec, 1, prompt_length + max_new_tokens, %{})

    inputs = %{
      "text_ids" => text_ids,
      "codec_ids" => codec_ids,
      "attention_mask" => Nx.broadcast(1, text_ids),
      "position_ids" => Nx.iota({1, prompt_length}, axis: 1),
      "cache" => cache
    }

    state = %{
      inputs: inputs,
      key: Nx.Random.key(opts[:seed]),
      frames: [],
      position: prompt_length
    }

    Enum.reduce_while(1..max_new_tokens//1, state, fn step, state ->
      outputs = talker_predict.(talker_params, state.inputs)
      logits = outputs.logits[[0, -1]]
      hidden_state = outputs.hidden_state[[.., -1]]

      generated = Enum.map(state.frames, &hd/1)
      logits = process_talker_logits(logits, spec, generated, step, opts[:repetition_penalty])
      {code, key} = choose(logits, strategy, state.key)

      if code == spec.codec_eos_token_id do
        {:halt, state}
      else
        {frame, key} =
          Enum.reduce(1..(spec.num_code_groups - 1)//1, {[code], key}, fn _group, {frame, key} ->
            %{logits: logits} =
              predictor_predict.(predictor_params, %{
                "hidden_state" => hidden_state,
                "codec_ids" => Nx.tensor([frame])
              })

            {next, key} = choose(logits[[0, -1]], predictor_strategy, key)
            {frame ++ [next], key}
          end)

        inputs = %{
          state.inputs
          | "text_ids" => Nx.tensor([[spec.tts_pad_token_id]]),
            "codec_ids" => Nx.tensor([[frame]]),
            "attention_mask" => Nx.tensor([[1]]),
            "position_ids" => Nx.tensor([[state.position]]),
            "cache" => outputs.cache
        }

        {:cont,
         %{
           state
           | inputs: inputs,
             key: key,
             frames: [frame | state.frames],
             position: state.position + 1
         }}
      end
    end)
    |> then(fn state ->
      case state.frames do
        [] -> Nx.broadcast(0, {0, spec.num_code_groups})
        frames -> frames |> Enum.reverse() |> Nx.tensor()
      end
    end)
  end

  defp process_talker_logits(logits, spec, generated, step, penalty) do
    logits = repetition_penalty(logits, generated, penalty)
    vocab_size = spec.vocab_size

    suppressed =
      Nx.iota({vocab_size})
      |> Nx.greater_equal(vocab_size - @special_codes)
      |> Nx.logical_and(Nx.not_equal(Nx.iota({vocab_size}), spec.codec_eos_token_id))

    suppressed =
      if step <= @min_frames do
        Nx.logical_or(suppressed, Nx.equal(Nx.iota({vocab_size}), spec.codec_eos_token_id))
      else
        suppressed
      end

    Nx.select(suppressed, Nx.Constants.neg_infinity(Nx.type(logits)), logits)
  end

  defp repetition_penalty(logits, [], _penalty), do: logits

  defp repetition_penalty(logits, generated, penalty) do
    indices = generated |> Enum.uniq() |> Nx.tensor() |> Nx.new_axis(-1)
    scores = Nx.gather(logits, indices)

    scores =
      Nx.select(Nx.less(scores, 0), Nx.multiply(scores, penalty), Nx.divide(scores, penalty))

    Nx.indexed_put(logits, indices, scores)
  end

  defp chooser(:greedy, _build_opts), do: :greedy

  defp chooser({:sampling, opts}, build_opts) do
    opts = Keyword.validate!(opts, top_k: 50, temperature: 1.0)
    {:sampling, Nx.Defn.jit(&sample(&1, &2, opts), build_opts)}
  end

  defp choose(logits, :greedy, key) do
    {logits |> Nx.argmax() |> Nx.to_number(), key}
  end

  defp choose(logits, {:sampling, sample}, key) do
    {code, key} = sample.(logits, key)
    {Nx.to_number(code), key}
  end

  defnp sample(logits, key, opts \\ []) do
    {top_logits, top_indices} = Nx.top_k(logits, k: opts[:top_k])
    probabilities = Axon.Activations.softmax(top_logits / opts[:temperature])
    {code, key} = Nx.Random.choice(key, top_indices, probabilities, samples: 1)
    {Nx.squeeze(code), key}
  end
end
