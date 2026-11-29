defmodule Bumblebee.Audio.Qwen3TTSTest do
  use ExUnit.Case, async: true

  import Bumblebee.TestHelpers

  @moduletag model_test_tags()

  @repo {:hf, "bumblebee-testing/tiny-random-Qwen3TTSForConditionalGeneration"}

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

    {text_ids, codec_ids} =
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

    inputs = %{
      "text_ids" => text_ids,
      "codec_ids" => codec_ids,
      "attention_mask" => Nx.broadcast(1, text_ids),
      "seed" => Nx.tensor([0], type: :s64)
    }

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
end
