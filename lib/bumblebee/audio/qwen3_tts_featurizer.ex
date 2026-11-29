defmodule Bumblebee.Audio.Qwen3TTSFeaturizer do
  alias Bumblebee.Shared

  import Nx.Defn

  options = [
    feature_size: [
      default: 128,
      doc: "the number of mel bands in each frame"
    ],
    sampling_rate: [
      default: 24_000,
      doc: "the sampling rate the audio must have, in Hertz"
    ],
    hop_length: [
      default: 256,
      doc: "the number of samples between the starts of consecutive frames"
    ],
    fft_length: [
      default: 1024,
      doc: "the size of the Fourier transform, which is also the window size"
    ],
    max_frequency: [
      default: 12_000,
      doc: "the highest frequency of the mel filters, in Hertz"
    ]
  ]

  @moduledoc """
  Qwen3-TTS featurizer for the speaker encoder, which turns a recording
  into its log mel spectrogram.

  The audio must be mono at `:sampling_rate`. A batch holds recordings
  of the same length, since every frame of a recording counts towards
  its speaker embedding.

  ## Configuration

  #{Shared.options_doc(options)}
  """

  defstruct Shared.option_defaults(options)

  @behaviour Bumblebee.Featurizer
  @behaviour Bumblebee.Configurable

  @impl true
  def config(featurizer, opts) do
    Shared.put_config_attrs(featurizer, opts)
  end

  @impl true
  def process_input(_featurizer, raw_samples) do
    raw_samples
    |> List.wrap()
    |> Enum.map(fn sample -> sample |> Nx.as_type(:f32) |> Nx.reshape({:auto}) end)
    |> Nx.stack()
  end

  @impl true
  def batch_template(featurizer, batch_size) do
    Nx.template({batch_size, featurizer.sampling_rate}, :f32)
  end

  @impl true
  def process_batch(featurizer, samples) do
    features =
      log_mel_spectrogram(samples,
        fft_length: featurizer.fft_length,
        hop_length: featurizer.hop_length,
        sampling_rate: featurizer.sampling_rate,
        mel_bins: featurizer.feature_size,
        max_mel: slaney_mel(featurizer.max_frequency)
      )

    %{"input_features" => features}
  end

  # NxSignal's filters take the top of the mel scale multiplied by its linear spacing
  defp slaney_mel(frequency) do
    spacing = 200 / 3

    if frequency < 1000 do
      frequency
    else
      spacing * (1000 / spacing + :math.log(frequency / 1000) / (:math.log(6.4) / 27))
    end
  end

  # As qwen-tts: frames of the audio reflected by (fft_length - hop_length) / 2 at each end,
  # under a Hann window, as magnitudes rather than powers
  defnp log_mel_spectrogram(samples, opts \\ []) do
    fft_length = opts[:fft_length]
    hop_length = opts[:hop_length]
    padding = div(fft_length - hop_length, 2)

    samples = reflect_pad(samples, padding)
    frames = frame(samples, fft_length, hop_length)
    window = NxSignal.Windows.hann(fft_length, is_periodic: true)
    spectrum = Nx.fft(frames * window)[[.., .., 0..div(fft_length, 2)]]
    magnitudes = Nx.sqrt(Nx.real(spectrum) ** 2 + Nx.imag(spectrum) ** 2 + 1.0e-9)

    filters =
      NxSignal.mel_filters(fft_length, opts[:mel_bins], opts[:sampling_rate],
        max_mel: opts[:max_mel]
      )

    filters = filters[[.., 0..div(fft_length, 2)]]
    mels = Nx.dot(magnitudes, [2], filters, [1])
    Nx.log(Nx.max(mels, 1.0e-5))
  end

  deftransformp reflect_pad(samples, padding) do
    length = Nx.axis_size(samples, 1)
    before = samples |> Nx.slice_along_axis(1, padding, axis: 1) |> Nx.reverse(axes: [1])

    after_ =
      samples
      |> Nx.slice_along_axis(length - padding - 1, padding, axis: 1)
      |> Nx.reverse(axes: [1])

    Nx.concatenate([before, samples, after_], axis: 1)
  end

  deftransformp frame(samples, fft_length, hop_length) do
    {batch_size, length} = Nx.shape(samples)
    num_frames = div(length - fft_length, hop_length) + 1

    indices =
      Nx.iota({num_frames, 1}) |> Nx.multiply(hop_length) |> Nx.add(Nx.iota({1, fft_length}))

    samples
    |> Nx.take(Nx.reshape(indices, {:auto}), axis: 1)
    |> Nx.reshape({batch_size, num_frames, fft_length})
  end

  defimpl Bumblebee.HuggingFace.Transformers.Config do
    def load(featurizer, data) do
      import Shared.Converters

      opts = convert!(data, sampling_rate: {"sampling_rate", number()})

      @for.config(featurizer, opts)
    end
  end
end
