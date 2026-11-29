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

  def text_to_speech_qwen3_tts(
        talker,
        code_predictor,
        decoder,
        tokenizer,
        %Text.GenerationConfig{} = generation_config,
        opts \\ []
      )
      when is_struct(talker.spec, Qwen3TTS) do
    opts =
      Keyword.validate!(opts, [
        :compile,
        :speaker_encoder,
        :speaker_encoder_featurizer,
        :encoder,
        defn_options: [],
        preallocate_params: false
      ])

    Shared.validate_architecture!(talker.spec, :for_speech_generation)
    Shared.validate_architecture!(code_predictor.spec, :code_predictor)
    Shared.validate_architecture!(decoder.spec, :decoder)

    speaker_encoder = opts[:speaker_encoder]
    featurizer = opts[:speaker_encoder_featurizer]
    encoder = opts[:encoder]

    if speaker_encoder do
      Shared.validate_architecture!(speaker_encoder.spec, :speaker_encoder)

      unless featurizer do
        raise ArgumentError,
              "got :speaker_encoder, but no :speaker_encoder_featurizer, which it needs"
      end
    end

    if encoder do
      Shared.validate_architecture!(encoder.spec, :encoder)
    end

    %{spec: spec} = talker
    preallocate_params = opts[:preallocate_params]
    defn_options = opts[:defn_options]

    compile =
      if compile = opts[:compile] do
        compile
        |> Keyword.validate!([:batch_size, :sequence_length])
        |> Shared.require_options!([:batch_size, :sequence_length])
      end

    batch_size = compile[:batch_size]
    sequence_length = compile[:sequence_length]

    tokenizer = Bumblebee.configure(tokenizer, add_special_tokens: false)
    languages = spec.codec_language_ids |> Map.keys() |> Enum.sort()
    generate_fun = build_generate(talker.model, code_predictor.model, spec, generation_config)

    # A cloned voice is generated on its own, outside batches and :compile, because the recording
    # has its own length
    clone? = speaker_encoder != nil and compile == nil
    batch_keys = Shared.sequence_batch_keys(sequence_length) ++ if(clone?, do: [:clone], else: [])

    Nx.Serving.new(
      fn batch_key, defn_options ->
        preallocate = &Shared.maybe_preallocate(&1, preallocate_params, defn_options)

        params = %{
          talker: preallocate.(talker.params),
          code_predictor: preallocate.(code_predictor.params)
        }

        decoder_params = preallocate.(decoder.params)
        decode_fun = build_predict(decoder.model, defn_options)

        case batch_key do
          :clone ->
            generate_fun = Nx.Defn.jit(generate_fun, defn_options)
            speaker_predict = build_predict(speaker_encoder.model, defn_options)
            speaker_params = preallocate.(speaker_encoder.params)
            encode = encoder && build_predict(encoder.model, defn_options)
            encoder_params = encoder && preallocate.(encoder.params)

            fn inputs ->
              inputs = Nx.Defn.jit_apply(&Function.identity/1, [inputs])

              features =
                Bumblebee.apply_featurizer(featurizer, inputs["audio"][0],
                  defn_options: defn_options
                )

              %{speaker_embedding: speaker_embedding} = speaker_predict.(speaker_params, features)

              ref_codes =
                if inputs["ref_ids"] do
                  %{audio_codes: audio_codes} =
                    encode.(encoder_params, %{"waveform" => inputs["audio"]})

                  audio_codes[0]
                end

              input_ids = Nx.to_flat_list(inputs["input_ids"])
              language_index = Nx.to_number(inputs["language"][0])
              language = if language_index >= 0, do: Enum.at(languages, language_index)

              reference_opts =
                if ref_codes,
                  do: [reference: {Nx.to_flat_list(inputs["ref_ids"]), ref_codes}],
                  else: []

              prompt =
                clone_prompt(spec, input_ids, language, speaker_embedding[0], reference_opts)

              seed = Nx.to_number(inputs["seed"][0])

              %{codes: codes, length: length} =
                generate_fun.(params, batch_inputs([prompt], [seed]))

              decode_clone(decode_fun, decoder_params, codes, length, ref_codes)
              |> Shared.serving_post_computation()
            end

          batch_key ->
            scope = {:generate, batch_key}

            generate_fun =
              Shared.compile_or_jit(generate_fun, scope, defn_options, compile != nil, fn ->
                {:sequence_length, sequence_length} = batch_key

                inputs = %{
                  "text_ids" => Nx.template({batch_size, sequence_length}, :s64),
                  "codec_ids" =>
                    Nx.template({batch_size, sequence_length, spec.num_code_groups}, :s64),
                  "attention_mask" => Nx.template({batch_size, sequence_length}, :s32),
                  "seed" => Nx.template({batch_size}, :s64)
                }

                [params, inputs]
              end)

            fn inputs ->
              inputs = Shared.maybe_pad(inputs, batch_size)
              %{codes: codes, length: length} = generate_fun.(params, inputs)

              decode(decode_fun, decoder_params, codes, length)
              |> Shared.serving_post_computation()
            end
        end
      end,
      defn_options
    )
    |> Nx.Serving.batch_size(batch_size)
    |> Nx.Serving.process_options(batch_keys: batch_keys)
    |> Nx.Serving.client_preprocessing(fn input ->
      {inputs, multi?} =
        Shared.validate_serving_input!(
          input,
          &validate_input(&1, spec, speaker_encoder != nil, encoder != nil)
        )

      batch =
        Nx.with_default_backend(Nx.BinaryBackend, fn ->
          case inputs do
            [%{reference: reference} = input] when reference != nil and not multi? ->
              unless clone? do
                raise ArgumentError, "cloning from :reference does not work with :compile"
              end

              input
              |> clone_inputs(languages, tokenizer)
              |> List.wrap()
              |> Nx.Batch.concatenate()
              |> Nx.Batch.key(:clone)

            inputs ->
              if Enum.any?(inputs, & &1.reference) do
                raise ArgumentError,
                      "cloning from :reference takes a single input, not a list"
              end

              prompts = Enum.map(inputs, &input_prompt(&1, spec, tokenizer))
              lengths = Enum.map(prompts, &Nx.axis_size(&1.inputs["text_ids"], 1))
              padded_length = padded_length(Enum.max(lengths), sequence_length)
              seeds = Enum.map(inputs, & &1.seed)

              batch_key =
                if sequence_length do
                  {:sequence_length, padded_length}
                else
                  :default
                end

              [batch_inputs(prompts, seeds, padded_length)]
              |> Nx.Batch.concatenate()
              |> Nx.Batch.key(batch_key)
          end
        end)

      {batch, multi?}
    end)
    |> Nx.Serving.client_postprocessing(fn {{waveform, num_samples}, _metadata}, multi? ->
      sampling_rate = decoder.spec.sample_rate

      waveform
      |> Nx.to_batched(1)
      |> Enum.zip(Nx.to_flat_list(num_samples))
      |> Enum.map(fn {waveform, num_samples} ->
        %{audio: waveform[0][0..(num_samples - 1)], sampling_rate: sampling_rate}
      end)
      |> Shared.normalize_output(multi?)
    end)
  end

  defp build_predict(model, defn_options) do
    {_, predict} = Axon.build(model)
    Nx.Defn.jit(predict, defn_options)
  end

  defp clone_inputs(input, languages, tokenizer) do
    %{text: text, language: language, reference: %{audio: audio, text: transcript}} = input

    input_ids =
      token_ids(tokenizer, "<|im_start|>assistant\n#{text}<|im_end|>\n<|im_start|>assistant\n")

    language_index = if language, do: Enum.find_index(languages, &(&1 == language))

    inputs = %{
      "input_ids" => Nx.tensor([input_ids]),
      "language" => Nx.tensor([language_index || -1]),
      "audio" => Nx.new_axis(audio, 0),
      "seed" => Nx.tensor([input.seed], type: :s64)
    }

    if transcript do
      ref_ids = token_ids(tokenizer, "<|im_start|>assistant\n#{transcript}<|im_end|>\n")
      Map.put(inputs, "ref_ids", Nx.tensor([ref_ids]))
    else
      inputs
    end
  end

  # As qwen-tts does, a full clone is decoded after the recording's own codes, and the part of
  # the waveform that the recording's codes take is cut off
  defp decode_clone(decode_fun, params, codes, length, nil) do
    decode(decode_fun, params, codes, length)
  end

  defp decode_clone(decode_fun, params, codes, length, ref_codes) do
    num_frames = Nx.to_number(length[0])
    all_codes = Nx.concatenate([ref_codes, codes[0][0..(num_frames - 1)]])
    %{waveform: waveform} = decode_fun.(params, %{"audio_codes" => Nx.new_axis(all_codes, 0)})
    num_ref_frames = Nx.axis_size(ref_codes, 0)
    num_samples = Nx.axis_size(waveform, 1)
    cut = div(num_ref_frames * num_samples, num_ref_frames + num_frames)
    {waveform[[.., cut..-1//1]], Nx.tensor([num_samples - cut])}
  end

  defp validate_input(text, spec, clone?, full_clone?) when is_binary(text) do
    validate_input(%{text: text}, spec, clone?, full_clone?)
  end

  defp validate_input(%{text: text} = input, spec, clone?, full_clone?) when is_binary(text) do
    language = input[:language]
    languages = Map.keys(spec.codec_language_ids)

    with :ok <- validate_language(language, languages),
         {:ok, reference} <- validate_reference(input, clone?, full_clone?) do
      {:ok,
       %{
         text: text,
         instruct: input[:instruct],
         language: language,
         reference: reference,
         seed: input[:seed] || :erlang.system_time()
       }}
    end
  end

  defp validate_input(input, _spec, _clone?, _full_clone?) do
    got = inspect(input)
    {:error, "expected a string or a map with :text, got: #{got}"}
  end

  defp validate_language(language, languages) do
    if language == nil or language in languages do
      :ok
    else
      expected = inspect(languages)
      got = inspect(language)
      {:error, "expected :language to be nil or one of #{expected}, got: #{got}"}
    end
  end

  defp validate_reference(input, clone?, full_clone?) do
    reference = input[:reference]

    cond do
      reference == nil ->
        {:ok, nil}

      input[:instruct] != nil ->
        {:error, "a voice is either cloned from :reference or described by :instruct, not both"}

      not clone? ->
        {:error, "cloning from :reference needs the serving's :speaker_encoder option"}

      true ->
        parse_reference(reference, full_clone?)
    end
  end

  defp parse_reference(reference, full_clone?) do
    case reference do
      %{audio: %Nx.Tensor{shape: {_}} = audio} ->
        transcript = reference[:text]

        if transcript != nil and not full_clone? do
          {:error, "cloning from a :reference with :text needs the serving's :encoder option"}
        else
          {:ok, %{audio: Nx.backend_copy(audio, Nx.BinaryBackend), text: transcript}}
        end

      reference ->
        got = inspect(reference)

        {:error,
         "expected :reference to be a map with a 1-dimensional :audio tensor, got: #{got}"}
    end
  end

  defp input_prompt(input, spec, tokenizer) do
    %{text: text, instruct: instruct, language: language} = input

    input_ids =
      token_ids(tokenizer, "<|im_start|>assistant\n#{text}<|im_end|>\n<|im_start|>assistant\n")

    instruct_ids = instruct && token_ids(tokenizer, "<|im_start|>user\n#{instruct}<|im_end|>\n")
    prompt(spec, input_ids, instruct_ids, language)
  end

  defp token_ids(tokenizer, text) do
    Bumblebee.apply_tokenizer(tokenizer, text)["input_ids"] |> Nx.to_flat_list()
  end

  defp padded_length(length, nil), do: length

  defp padded_length(length, sequence_length) do
    lengths = sequence_length |> List.wrap() |> Enum.sort()

    if padded_length = Enum.find(lengths, &(&1 >= length)) do
      padded_length
    else
      max_length = List.last(lengths)

      raise ArgumentError,
            "the prompt has #{length} tokens, but the maximum :sequence_length is #{max_length}"
    end
  end

  @doc """
  Batches prompts built by `prompt/4` or `clone_prompt/5`, with one seed
  each, into the inputs of the function built by `build_generate/4`.

  Each prompt is padded on the left to `padded_length`, which defaults
  to the longest prompt's length.
  """
  def batch_inputs(prompts, seeds, padded_length \\ nil) do
    lengths = Enum.map(prompts, &Nx.axis_size(&1.inputs["text_ids"], 1))
    padded_length = padded_length || Enum.max(lengths)
    trailing_length = prompts |> Enum.map(&length(&1.trailing_text_ids)) |> Enum.max()

    prompts
    |> Enum.zip(seeds)
    |> Enum.map(fn {prompt, seed} ->
      padded_inputs(prompt, seed, padded_length, trailing_length)
    end)
    |> Enum.reduce(fn inputs, acc ->
      Map.merge(acc, inputs, fn _key, left, right -> Nx.concatenate([left, right]) end)
    end)
  end

  defp padded_inputs(prompt, seed, padded_length, trailing_length) do
    %{inputs: inputs, trailing_text_ids: trailing_text_ids} = prompt
    padding = padded_length - Nx.axis_size(inputs["text_ids"], 1)

    pad = fn tensor, value ->
      sizes = [{0, 0, 0}, {padding, 0, 0}] ++ List.duplicate({0, 0, 0}, Nx.rank(tensor) - 2)
      Nx.pad(tensor, value, sizes)
    end

    padded =
      Map.new(inputs, fn
        {"speaker_embedding", tensor} -> {"speaker_embedding", tensor}
        {"codec_ids", tensor} -> {"codec_ids", tensor |> Nx.as_type(:s64) |> pad.(-1)}
        {name, tensor} -> {name, tensor |> Nx.as_type(:s64) |> pad.(0)}
      end)
      |> Map.put("attention_mask", pad.(Nx.broadcast(1, inputs["text_ids"]), 0))
      |> Map.put("seed", Nx.tensor([seed], type: :s64))

    # Text that does not fit in the prompt goes to the frames, so it is padded on the right,
    # with -1 where the text padding token takes over
    if trailing_length > 0 do
      missing = List.duplicate(-1, trailing_length - length(trailing_text_ids))
      trailing = Nx.tensor([trailing_text_ids ++ missing], type: :s64)
      Map.put(padded, "trailing_text_ids", trailing)
    else
      padded
    end
  end

  # Each prompt's frames are decoded on their own, without the frames after its end
  defp decode(decode_fun, params, codes, length) do
    waveforms =
      for {num_frames, index} <- Enum.with_index(Nx.to_flat_list(length)) do
        if num_frames > 0 do
          audio_codes = codes[[index..index, 0..(num_frames - 1)]]
          decode_fun.(params, %{"audio_codes" => audio_codes}).waveform
        end
      end

    num_samples = Enum.map(waveforms, &if(&1, do: Nx.axis_size(&1, 1), else: 0))
    max_samples = Enum.max(num_samples)

    waveform =
      waveforms
      |> Enum.map(fn
        nil ->
          Nx.broadcast(0.0, {1, max_samples})

        waveform ->
          Nx.pad(waveform, 0.0, [{0, 0, 0}, {0, max_samples - Nx.axis_size(waveform, 1), 0}])
      end)
      |> Nx.concatenate()

    {waveform, Nx.tensor(num_samples)}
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

  Returns a map with the talker's `:inputs` and the `:trailing_text_ids`
  that generation adds to the frames, for `batch_inputs/3`.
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
  Builds a numerical function that generates frames of audio codes,
  as `Bumblebee.Text.Generation.build_generate/4` does for tokens.

  The function takes `%{talker: params, code_predictor: params}` and
  the inputs built by `batch_inputs/3`. It returns `%{codes: codes, length:
  length}`, where `codes` is `{batch_size, max_new_tokens,
  num_code_groups}` and `length` is the number of frames of each
  prompt, without the end of speech.

  The generation config sets the strategy for every code, and the
  repetition penalty for the first code of each frame.

  ## Streaming

  After every frame, the function invokes the `:frame` hook with a
  tuple of an ignored tensor and a map of `:frame`, the new frame,
  `:finished?`, and `:length`, the number of frames so far, each with
  a leading batch dimension.
  """
  def build_generate(
        talker_model,
        code_predictor_model,
        %Qwen3TTS{} = spec,
        %Text.GenerationConfig{} = config
      ) do
    max_new_tokens =
      config.max_new_tokens ||
        raise ArgumentError, "expected :max_new_tokens to be set in the generation config"

    unless config.strategy.type in [:greedy_search, :multinomial_sampling] do
      type = inspect(config.strategy.type)

      raise ArgumentError,
            "expected the generation strategy to be :greedy_search or :multinomial_sampling, got: #{type}"
    end

    {_, talker_predict} = Axon.build(talker_model)
    {_, predictor_predict} = Axon.build(code_predictor_model)

    special_ids =
      Enum.to_list((spec.vocab_size - @special_codes)..(spec.vocab_size - 1)) --
        [spec.codec_eos_token_id]

    talker_config = %{
      config
      | eos_token_id: spec.codec_eos_token_id,
        suppressed_token_ids: config.suppressed_token_ids ++ special_ids
    }

    {talker_init, talker_process} =
      Text.Generation.get_logits_processor(fn _ -> @min_frames end, talker_config, [])

    predictor_config = %Text.GenerationConfig{
      strategy: config.strategy,
      temperature: config.temperature
    }

    {predictor_init, predictor_process} =
      Text.Generation.get_logits_processor(nil, predictor_config, [])

    &generate_impl(
      &1,
      &2,
      talker_predict,
      predictor_predict,
      talker_init,
      talker_process,
      predictor_init,
      predictor_process,
      spec: spec,
      max_new_tokens: max_new_tokens,
      strategy: config.strategy
    )
  end

  defnp generate_impl(
          params,
          inputs,
          talker_predict,
          predictor_predict,
          talker_init,
          talker_process,
          predictor_init,
          predictor_process,
          opts \\ []
        ) do
    max_new_tokens = opts[:max_new_tokens]

    {seed, inputs} = pop_seed(inputs)
    {trailing_text_ids, inputs} = pop_trailing_text_ids(inputs)
    inputs = prepare_inputs(inputs, opts[:spec], max_new_tokens)
    state = init_state(inputs, seed, trailing_text_ids, talker_init, predictor_init, opts)

    # The loop works with inputs of length 1, so the prompt goes outside
    {state, inputs} =
      step(
        state,
        inputs,
        params,
        talker_predict,
        predictor_predict,
        talker_process,
        predictor_process,
        opts
      )

    {state, _inputs, _params} =
      while {state, inputs, params},
            state.length < max_new_tokens and Nx.any(state.finished? == 0) do
        {state, inputs} =
          step(
            state,
            inputs,
            params,
            talker_predict,
            predictor_predict,
            talker_process,
            predictor_process,
            opts
          )

        {state, inputs, params}
      end

    %{codes: state.codes, length: state.num_frames}
  end

  deftransformp pop_seed(inputs), do: Map.pop!(inputs, "seed")

  deftransformp pop_trailing_text_ids(inputs) do
    {batch_size, _} = Nx.shape(inputs["text_ids"])
    none = Nx.broadcast(Nx.tensor(-1, type: :s64), {batch_size, 1})
    {trailing_text_ids, inputs} = Map.pop(inputs, "trailing_text_ids")
    {trailing_text_ids || none, inputs}
  end

  deftransformp prepare_inputs(inputs, spec, max_new_tokens) do
    attention_mask = inputs["attention_mask"]
    {batch_size, length} = Nx.shape(attention_mask)

    position_ids =
      attention_mask
      |> Nx.cumulative_sum(axis: 1)
      |> Nx.subtract(Nx.select(attention_mask, 1, 0))

    inputs
    |> Map.put("position_ids", position_ids)
    |> Map.put("cache", Qwen3TTS.init_cache(spec, batch_size, length + max_new_tokens, %{}))
  end

  defnp init_state(inputs, seed, trailing_text_ids, talker_init, predictor_init, opts \\ []) do
    spec = opts[:spec]
    max_new_tokens = opts[:max_new_tokens]
    text_ids = inputs["text_ids"]
    {batch_size, _} = Nx.shape(text_ids)

    sequences = Nx.broadcast(Nx.tensor(0, type: :s64), {batch_size, max_new_tokens})
    frame = Nx.broadcast(Nx.tensor(0, type: :s64), {batch_size, spec.num_code_groups})

    %{
      codes:
        Nx.broadcast(Nx.tensor(0, type: :s64), {batch_size, max_new_tokens, spec.num_code_groups}),
      sequences: sequences,
      length: 0,
      # Padding batch items are full of zeros and finish right away
      finished?: Nx.all(text_ids == 0, axes: [1]),
      num_frames: Nx.broadcast(Nx.tensor(0, type: :s64), {batch_size}),
      key: seed |> Nx.vectorize(:batch) |> Nx.Random.key(),
      trailing_text_ids: trailing_text_ids,
      talker_states: talker_init.(context(sequences, 0, 0)),
      predictor_states: predictor_init.(context(frame, 1, 1)),
      # The ignored value that the hook is attached to
      ignored: Nx.broadcast(0, {batch_size})
    }
  end

  deftransformp context(sequences, length, input_length) do
    %{sequence: Nx.vectorize(sequences, :batch), length: length, input_length: input_length}
  end

  # The talker predicts the first code of the frame, then the code predictor the others
  defnp step(
          state,
          inputs,
          params,
          talker_predict,
          predictor_predict,
          talker_process,
          predictor_process,
          opts \\ []
        ) do
    spec = opts[:spec]
    strategy = opts[:strategy]
    num_code_groups = spec.num_code_groups

    outputs = talker_predict.(params.talker, inputs)
    {batch_size, length, _} = Nx.shape(outputs.logits)
    logits = outputs.logits[[.., length - 1]]
    hidden_state = outputs.hidden_state[[.., length - 1]]

    # Every random number of the frame is drawn at once, because each draw costs about 5 ms on
    # EMLX
    {uniform, key} = Nx.Random.uniform(state.key, 1.0e-10, 1.0, shape: {num_code_groups})
    uniform = Nx.devectorize(uniform, keep_names: false)

    {logits, talker_states} =
      process_logits(
        talker_process,
        logits,
        context(state.sequences, state.length, 0),
        state.talker_states
      )

    first = choose(logits, uniform[[.., 0]], strategy)

    frame =
      Nx.broadcast(Nx.tensor(0, type: :s64), {batch_size, num_code_groups})
      |> Nx.put_slice([0, 0], Nx.new_axis(first, 1))

    {frame, predictor_states} =
      predict_codes(
        frame,
        uniform,
        hidden_state,
        params.code_predictor,
        predictor_predict,
        predictor_process,
        state.predictor_states,
        opts
      )

    finished? = state.finished? or first == spec.codec_eos_token_id
    num_frames = state.num_frames + Nx.select(finished?, 0, 1)
    data = %{frame: frame, finished?: finished?, length: num_frames}
    {ignored, _data} = io_call({state.ignored, data}, :frame)

    state = %{
      state
      | codes: Nx.put_slice(state.codes, [0, state.length, 0], Nx.new_axis(frame, 1)),
        sequences: Nx.put_slice(state.sequences, [0, state.length], Nx.new_axis(first, 1)),
        length: state.length + 1,
        finished?: finished?,
        num_frames: num_frames,
        key: key,
        talker_states: talker_states,
        predictor_states: predictor_states,
        ignored: ignored
    }

    position_ids = inputs["position_ids"]
    position_length = Nx.axis_size(position_ids, 1)

    inputs = %{
      "text_ids" =>
        next_text_ids(state.trailing_text_ids, state.length - 1,
          pad_token_id: spec.tts_pad_token_id
        ),
      "codec_ids" => Nx.new_axis(frame, 1),
      "attention_mask" => Nx.broadcast(1, {batch_size, 1}),
      "position_ids" => position_ids[[.., (position_length - 1)..-1//1]] + 1,
      "cache" => outputs.cache
    }

    {state, inputs}
  end

  # The next token of the text that did not fit in the prompt, or the text padding token
  defnp next_text_ids(trailing_text_ids, index, opts \\ []) do
    trailing_length = Nx.axis_size(trailing_text_ids, 1)

    text_ids =
      Nx.slice_along_axis(trailing_text_ids, Nx.min(index, trailing_length - 1), 1, axis: 1)

    text_ids = Nx.select(index < trailing_length, text_ids, -1)
    Nx.select(text_ids < 0, opts[:pad_token_id], text_ids)
  end

  defnp process_logits(process_fun, logits, context, states) do
    logits = Nx.vectorize(logits, :batch)
    {states, logits} = process_fun.(logits, context, states)
    {Nx.devectorize(logits, keep_names: false), states}
  end

  # Unrolled rather than a while loop, so the whole frame is one straight graph; the code
  # predictor reads the whole frame each time, and being causal, the codes not chosen yet do
  # not change the logits of the codebook being chosen
  deftransformp predict_codes(
                  frame,
                  uniform,
                  hidden_state,
                  params,
                  predictor_predict,
                  predictor_process,
                  states,
                  opts
                ) do
    num_code_groups = opts[:spec].num_code_groups

    Enum.reduce(1..(num_code_groups - 1)//1, {frame, states}, fn group, {frame, states} ->
      %{logits: logits} =
        predictor_predict.(params, %{
          "hidden_state" => hidden_state,
          "codec_ids" => frame[[.., 0..(num_code_groups - 2)//1]]
        })

      {logits, states} =
        process_logits(
          predictor_process,
          logits[[.., group - 1]],
          context(frame, group, 1),
          states
        )

      code = choose(logits, uniform[[.., group]], opts[:strategy])
      {Nx.put_slice(frame, [0, group], Nx.new_axis(code, 1)), states}
    end)
  end

  deftransformp choose(logits, uniform, strategy) do
    code =
      case strategy.type do
        :greedy_search -> Nx.argmax(logits, axis: -1)
        :multinomial_sampling -> sample(logits, uniform)
      end

    Nx.as_type(code, :s64)
  end

  # Draws from the softmax of the logits by inverting its cumulative distribution
  defnp sample(logits, uniform) do
    probabilities = logits |> Nx.as_type(:f32) |> Axon.Activations.softmax()
    cumulative = Nx.cumulative_sum(probabilities, axis: 1)
    total = cumulative[[.., -1..-1//1]]
    Nx.sum(cumulative < Nx.new_axis(uniform, 1) * total, axes: [1])
  end
end
