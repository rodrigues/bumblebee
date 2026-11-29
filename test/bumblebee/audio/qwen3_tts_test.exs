defmodule Bumblebee.Audio.Qwen3TTSTest do
  use ExUnit.Case, async: true

  import Bumblebee.TestHelpers

  @moduletag model_test_tags()

  @repo {:hf, "bumblebee-testing/tiny-random-Qwen3TTSForConditionalGeneration"}
  @base_repo {:hf, "bumblebee-testing/tiny-random-Qwen3TTSForConditionalGeneration-base"}

  @input_ids [1, 2, 3, 10, 11, 12, 13, 14, 4, 5, 1, 2, 3]
  @ref_ids [1, 2, 3, 30, 31, 32, 4, 5]

  # Six frames: the text with the transcript is longer than the recording, so generation adds
  # the rest of the text to the first frames
  @short_ref_codes [
    [27, 7, 1, 25],
    [9, 24, 13, 29],
    [15, 20, 20, 16],
    [13, 9, 5, 22],
    [10, 19, 0, 5],
    [17, 30, 3, 23]
  ]

  # Twelve frames: longer than the text, which the prompt pads
  @long_ref_codes [
    [16, 23, 15, 17],
    [4, 21, 20, 23],
    [27, 1, 26, 27],
    [19, 24, 26, 19],
    [11, 16, 19, 20],
    [0, 18, 13, 11],
    [17, 16, 18, 26],
    [23, 25, 29, 5],
    [29, 16, 20, 7],
    [30, 19, 15, 23],
    [11, 9, 16, 13],
    [6, 14, 0, 1]
  ]

  test ":for_speech_generation" do
    assert {:ok, %{model: model, params: params, spec: spec}} = Bumblebee.load_model(@repo)

    assert %Bumblebee.Audio.Qwen3TTS{
             architecture: :for_speech_generation,
             num_code_groups: 4,
             codec_language_ids: %{"english" => 1050, "portuguese" => 1051}
           } = spec

    none = [-1, -1, -1, -1]
    pad = [1040, -1, -1, -1]

    # A prompt as voice design builds it, then one frame with a code in every codebook
    inputs = %{
      "text_ids" => Nx.tensor([[1, 2, 3, 997, 997, 997, 997, 998, 10, 11, 12, 999, 997, 997]]),
      "codec_ids" =>
        Nx.tensor([
          [
            none,
            none,
            none,
            [1043, -1, -1, -1],
            [1045, -1, -1, -1],
            [1051, -1, -1, -1],
            [1046, -1, -1, -1],
            pad,
            pad,
            pad,
            pad,
            pad,
            [1041, -1, -1, -1],
            [5, 6, 7, 8]
          ]
        ])
    }

    outputs = Axon.predict(model, params, inputs)

    assert Nx.shape(outputs.logits) == {1, 14, 1056}

    assert_all_close(
      outputs.logits[[.., -3..-1//1, 0..2]],
      Nx.tensor([[[0.1589, 0.2217, 0.5219], [0.4675, 0.3192, 0.5210], [0.5044, 0.2807, 0.6791]]])
    )

    assert_all_close(
      outputs.hidden_state[[.., -3..-1//1, 0..2]],
      Nx.tensor([
        [[0.0229, 0.1202, -0.5153], [-0.1167, 0.1422, -0.5833], [-0.0503, 0.0801, -0.4265]]
      ])
    )
  end

  test ":code_predictor" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model(@repo, architecture: :code_predictor)

    assert %Bumblebee.Audio.Qwen3TTS{architecture: :code_predictor} = spec

    inputs = %{
      "hidden_state" => Nx.sin(Nx.iota({1, 32}, type: :f32)),
      "codec_ids" => Nx.tensor([[3, 17, 30]])
    }

    outputs = Axon.predict(model, params, inputs)

    assert Nx.shape(outputs.logits) == {1, 3, 32}

    assert_all_close(
      outputs.logits[[.., .., 0..3]],
      Nx.tensor([
        [
          [-0.2007, 0.1785, -0.2120, 0.2039],
          [-0.0181, 0.0025, 0.4067, 0.3979],
          [-0.3932, -0.4726, -0.0448, 0.1854]
        ]
      ])
    )
  end

  test "generates the codes of a designed voice greedily" do
    {:ok, talker} = Bumblebee.load_model(@repo)
    {:ok, code_predictor} = Bumblebee.load_model(@repo, architecture: :code_predictor)

    input_ids = [1, 2, 3, 10, 11, 12, 13, 14, 4, 5, 1, 2, 3]
    instruct_ids = [1, 6, 3, 20, 21, 22, 4, 3]

    prompt =
      Bumblebee.Audio.TextToSpeechQwen3TTS.prompt(
        talker.spec,
        input_ids,
        instruct_ids,
        "portuguese"
      )

    {:ok, generation_config} = Bumblebee.load_generation_config(@repo)

    generation_config =
      Bumblebee.configure(generation_config,
        max_new_tokens: 11,
        strategy: %{type: :greedy_search}
      )

    generate =
      Bumblebee.Audio.TextToSpeechQwen3TTS.build_generate(
        talker.model,
        code_predictor.model,
        talker.spec,
        generation_config
      )

    pid = self()
    on_frame = fn {_ignored, data} -> send(pid, {:frame, data.length}) end
    generate = Nx.Defn.jit(generate, hooks: %{frame: on_frame})

    params = %{talker: talker.params, code_predictor: code_predictor.params}

    inputs = Bumblebee.Audio.TextToSpeechQwen3TTS.batch_inputs([prompt], [0])
    %{codes: codes, length: length} = generate.(params, inputs)

    for frames <- 1..11 do
      assert_received {:frame, length}
      assert Nx.to_flat_list(length) == [frames]
    end

    assert Nx.to_flat_list(length) == [11]

    assert Nx.to_list(codes[0]) == [
             [17, 30, 2, 8],
             [17, 4, 12, 29],
             [17, 30, 8, 15],
             [17, 30, 8, 26],
             [17, 30, 2, 8],
             [17, 4, 12, 22],
             [17, 30, 2, 8],
             [17, 4, 12, 22],
             [17, 30, 2, 8],
             [17, 4, 12, 22],
             [17, 30, 8, 15]
           ]
  end

  describe "cloning a voice" do
    setup do
      {:ok, talker} = Bumblebee.load_model(@base_repo)
      {:ok, code_predictor} = Bumblebee.load_model(@base_repo, architecture: :code_predictor)
      {:ok, speaker_encoder} = Bumblebee.load_model(@base_repo, architecture: :speaker_encoder)

      featurizer = Bumblebee.configure(Bumblebee.Audio.Qwen3TTSFeaturizer)
      inputs = Bumblebee.apply_featurizer(featurizer, waveform())

      %{speaker_embedding: speaker_embedding} =
        Axon.predict(speaker_encoder.model, speaker_encoder.params, inputs)

      %{
        talker: talker,
        code_predictor: code_predictor,
        speaker_encoder: speaker_encoder,
        speaker_embedding: speaker_embedding[0]
      }
    end

    test ":speaker_encoder", %{speaker_encoder: speaker_encoder, speaker_embedding: embedding} do
      assert %Bumblebee.Audio.Qwen3TTS{
               architecture: :speaker_encoder,
               speaker_encoder_hidden_sizes: [8, 8, 8, 8, 24],
               speaker_embedding_size: 32
             } = speaker_encoder.spec

      assert Nx.shape(embedding) == {32}

      assert_all_close(
        embedding[0..5],
        Nx.tensor([-153.3297, -351.5466, -148.9121, 75.5759, 122.7047, 102.2133]),
        rtol: 1.0e-4,
        atol: 1.0e-3
      )
    end

    test "from the speaker embedding alone", context do
      prompt =
        Bumblebee.Audio.TextToSpeechQwen3TTS.clone_prompt(
          context.talker.spec,
          @input_ids,
          "english",
          context.speaker_embedding
        )

      assert_prompt_logits(context.talker, prompt, 10, [
        [-0.1426, 0.3221, -0.9863],
        [0.5805, 0.2907, -0.4226],
        [0.4324, -0.0036, -0.3268]
      ])

      assert generate(context, prompt) == [
               [6, 26, 16, 31],
               [7, 29, 27, 13],
               [31, 10, 13, 4],
               [28, 30, 13, 26],
               [14, 2, 16, 4],
               [6, 2, 16, 31],
               [14, 6, 17, 10],
               [31, 26, 16, 4],
               [31, 10, 13, 4],
               [28, 15, 18, 9],
               [31, 10, 23, 12]
             ]
    end

    test "fully, from a recording shorter than the text", context do
      prompt =
        Bumblebee.Audio.TextToSpeechQwen3TTS.clone_prompt(
          context.talker.spec,
          @input_ids,
          "english",
          context.speaker_embedding,
          reference: {@ref_ids, Nx.tensor(@short_ref_codes)}
        )

      assert_prompt_logits(context.talker, prompt, 16, [
        [0.4700, 0.4226, -0.2959],
        [0.5245, 0.1363, 0.0236],
        [0.3640, -0.2018, -0.8573]
      ])

      assert generate(context, prompt) == [
               [14, 2, 16, 4],
               [31, 10, 13, 4],
               [28, 30, 13, 26],
               [14, 2, 16, 4],
               [31, 2, 16, 4],
               [31, 26, 16, 31],
               [6, 1, 16, 31],
               [14, 6, 17, 10],
               [31, 26, 16, 4],
               [31, 10, 13, 4],
               [28, 30, 13, 26]
             ]
    end

    test "fully, from a recording longer than the text", context do
      prompt =
        Bumblebee.Audio.TextToSpeechQwen3TTS.clone_prompt(
          context.talker.spec,
          @input_ids,
          "english",
          context.speaker_embedding,
          reference: {@ref_ids, Nx.tensor(@long_ref_codes)}
        )

      assert_prompt_logits(context.talker, prompt, 22, [
        [0.1472, -0.2318, 0.2146],
        [0.2891, -0.5880, -0.1892],
        [0.4612, -0.0879, 0.3357]
      ])

      assert generate(context, prompt) == [
               [31, 10, 13, 4],
               [31, 10, 13, 26],
               [14, 2, 16, 4],
               [31, 10, 13, 4],
               [31, 10, 13, 26],
               [14, 2, 16, 4],
               [31, 10, 13, 4],
               [31, 10, 13, 14],
               [14, 2, 16, 4],
               [31, 10, 13, 4],
               [31, 10, 13, 14]
             ]
    end
  end

  defp assert_prompt_logits(talker, prompt, length, expected) do
    outputs = Axon.predict(talker.model, talker.params, prompt.inputs)
    assert {1, ^length, _} = Nx.shape(outputs.logits)
    assert_all_close(outputs.logits[[0, -3..-1//1, 0..2]], Nx.tensor(expected))
  end

  defp generate(context, prompt) do
    %{talker: talker, code_predictor: code_predictor} = context
    {:ok, generation_config} = Bumblebee.load_generation_config(@base_repo)

    generation_config =
      Bumblebee.configure(generation_config,
        max_new_tokens: 11,
        strategy: %{type: :greedy_search}
      )

    generate =
      Bumblebee.Audio.TextToSpeechQwen3TTS.build_generate(
        talker.model,
        code_predictor.model,
        talker.spec,
        generation_config
      )

    params = %{talker: talker.params, code_predictor: code_predictor.params}
    inputs = Bumblebee.Audio.TextToSpeechQwen3TTS.batch_inputs([prompt], [0])
    %{codes: codes, length: length} = Nx.Defn.jit(generate).(params, inputs)
    num_frames = Nx.to_number(length[0])
    Nx.to_list(codes[0][0..(num_frames - 1)])
  end

  # 0.3 s at 24 kHz: a rising tone and a quiet high one
  defp waveform() do
    t = Nx.divide(Nx.iota({7200}, type: :f32), 24_000)
    phase = Nx.multiply(Nx.multiply(2 * :math.pi(), Nx.add(200, Nx.multiply(600, t))), t)
    high = Nx.sin(Nx.multiply(2 * :math.pi() * 3100, t))
    Nx.add(Nx.multiply(0.5, Nx.sin(phase)), Nx.multiply(0.05, high))
  end
end
