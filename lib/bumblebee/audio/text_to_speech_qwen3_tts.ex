defmodule Bumblebee.Audio.TextToSpeechQwen3TTS do
  @moduledoc false

  import Nx.Defn

  alias Bumblebee.Audio.Qwen3TTS
  alias Bumblebee.Shared
  alias Bumblebee.Text

  # The talker never predicts the last 1024 codes of its vocabulary, the special ones, except
  # the end of speech
  @special_codes 1024

  # The end of speech is suppressed until this many frames are generated
  @min_frames 2

  @cache_bucket 256

  def text_to_speech_qwen3_tts(
        talker,
        code_predictor,
        decoder,
        tokenizer,
        %Text.GenerationConfig{} = generation_config,
        opts \\ []
      )
      when is_struct(talker.spec, Qwen3TTS) do
    opts = Keyword.validate!(opts, defn_options: [], preallocate_params: false)

    Shared.validate_architecture!(talker.spec, :for_speech_generation)
    Shared.validate_architecture!(code_predictor.spec, :code_predictor)
    Shared.validate_architecture!(decoder.spec, :decoder)

    %{spec: spec} = talker
    preallocate_params = opts[:preallocate_params]
    defn_options = opts[:defn_options]
    tokenizer = Bumblebee.configure(tokenizer, add_special_tokens: false)

    generate_opts = [
      max_new_tokens: generation_config.max_new_tokens,
      strategy: strategy_from_config(generation_config)
    ]

    Nx.Serving.new(
      fn defn_options ->
        talker =
          Map.update!(
            talker,
            :params,
            &Shared.maybe_preallocate(&1, preallocate_params, defn_options)
          )

        code_predictor =
          Map.update!(
            code_predictor,
            :params,
            &Shared.maybe_preallocate(&1, preallocate_params, defn_options)
          )

        decoder_params =
          Shared.maybe_preallocate(decoder.params, preallocate_params, defn_options)

        generate_fun =
          build_generate(talker, code_predictor, [defn_options: defn_options] ++ generate_opts)

        {_, decode} = Axon.build(decoder.model)
        decode = Nx.Defn.jit(decode, defn_options)

        fn batch ->
          {text_ids, codec_ids, seed} = Nx.Defn.jit_apply(&Function.identity/1, [batch])
          codes = generate_fun.(text_ids, codec_ids, Nx.to_number(seed[0]))

          case Nx.axis_size(codes, 0) do
            0 ->
              Nx.broadcast(0.0, {1, 0})

            _ ->
              %{waveform: waveform} =
                decode.(decoder_params, %{"audio_codes" => Nx.new_axis(codes, 0)})

              waveform
          end
        end
      end,
      defn_options
    )
    |> Nx.Serving.client_preprocessing(fn input ->
      %{text: text, instruct: instruct, language: language, seed: seed} =
        case validate_input(input, spec) do
          {:ok, input} -> input
          {:error, message} -> raise ArgumentError, "invalid input, #{message}"
        end

      input_ids =
        token_ids(tokenizer, "<|im_start|>assistant\n#{text}<|im_end|>\n<|im_start|>assistant\n")

      instruct_ids = instruct && token_ids(tokenizer, "<|im_start|>user\n#{instruct}<|im_end|>\n")
      {text_ids, codec_ids} = prompt(spec, input_ids, instruct_ids, language)
      seed = Nx.tensor([seed], type: :s64)

      {Nx.Batch.concatenate([{text_ids, codec_ids, seed}]), {}}
    end)
    |> Nx.Serving.client_postprocessing(fn {audio, _metadata}, {} ->
      %{
        audio: Nx.backend_transfer(audio[0], Nx.BinaryBackend),
        sampling_rate: decoder.spec.sample_rate
      }
    end)
  end

  defp validate_input(text, spec) when is_binary(text), do: validate_input(%{text: text}, spec)

  defp validate_input(%{text: text} = input, spec) when is_binary(text) do
    language = input[:language]
    languages = Map.keys(spec.codec_language_ids)

    if language == nil or language in languages do
      {:ok,
       %{
         text: text,
         instruct: input[:instruct],
         language: language,
         seed: input[:seed] || :erlang.system_time()
       }}
    else
      expected = inspect(languages)
      got = inspect(language)
      {:error, "expected :language to be nil or one of #{expected}, got: #{got}"}
    end
  end

  defp validate_input(input, _spec) do
    got = inspect(input)
    {:error, "expected a string or a map with :text, got: #{got}"}
  end

  defp token_ids(tokenizer, text) do
    Bumblebee.apply_tokenizer(tokenizer, text)["input_ids"] |> Nx.to_flat_list()
  end

  defp strategy_from_config(generation_config) do
    case generation_config.strategy do
      %{type: :greedy_search} ->
        :greedy

      %{type: :multinomial_sampling, top_k: top_k} = strategy
      when not is_map_key(strategy, :top_p) ->
        {:sampling, top_k: top_k, temperature: generation_config.temperature || 1.0}

      strategy ->
        got = inspect(strategy)

        raise ArgumentError,
              "expected the generation strategy to be :greedy_search, or :multinomial_sampling with :top_k and without :top_p, got: #{got}"
    end
  end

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

  The options of `build_generate/3`, except `:defn_options`, and:

    * `:seed` - the random seed for sampling. Defaults to `0`

    * `:compiler` - the compiler for the models, such as `EXLA`

  """
  def generate(talker, code_predictor, text_ids, codec_ids, opts \\ []) do
    {seed, opts} = Keyword.pop(opts, :seed, 0)
    {compiler, opts} = Keyword.pop(opts, :compiler)
    defn_options = if compiler, do: [compiler: compiler], else: []
    generate_fun = build_generate(talker, code_predictor, [defn_options: defn_options] ++ opts)
    generate_fun.(text_ids, codec_ids, seed)
  end

  @doc """
  Builds a function that generates frames of audio codes from a prompt
  built by `prompt/4` and a random seed, as `generate/5` does.

  The models are compiled once, when the function is built.

  ## Options

    * `:max_new_tokens` - the maximum number of frames. Defaults to `2048`

    * `:repetition_penalty` - the penalty on first codes already
      generated. Defaults to `1.05`

    * `:strategy` - `:greedy` or `{:sampling, top_k: k, temperature: t}`,
      for the first code of each frame. Defaults to
      `{:sampling, top_k: 50, temperature: 0.9}`

    * `:code_predictor_strategy` - the same, for the other codes.
      Defaults to the value of `:strategy`

    * `:on_frame` - a function called with the number of frames
      generated so far, after each frame, such as to show progress

    * `:defn_options` - the options for JIT compilation. Defaults to `[]`

  """
  def build_generate(talker, code_predictor, opts \\ []) do
    opts =
      Keyword.validate!(opts, [
        :code_predictor_strategy,
        :on_frame,
        max_new_tokens: 2048,
        repetition_penalty: 1.05,
        strategy: {:sampling, top_k: 50, temperature: 0.9},
        defn_options: []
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

    defn_options = opts[:defn_options]
    talker_step = Nx.Defn.jit(talker_predict, defn_options)
    frame_step = Nx.Defn.jit(&frame_step(&1, &2, &3, &4, &5, &6, step_opts), defn_options)
    max_new_tokens = opts[:max_new_tokens]

    fn text_ids, codec_ids, seed ->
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
        key: Nx.Random.key(seed),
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
