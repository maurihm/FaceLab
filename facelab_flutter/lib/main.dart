import 'dart:convert';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const FaceLabApp());
}

class FaceLabApp extends StatelessWidget {
  const FaceLabApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'FaceLab - Reconocimiento Facial',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF0284C7)),
        useMaterial3: true,
      ),
      home: const FaceLabScreen(),
    );
  }
}

class FaceLabScreen extends StatefulWidget {
  const FaceLabScreen({super.key});

  @override
  State<FaceLabScreen> createState() => _FaceLabScreenState();
}

class _FaceLabScreenState extends State<FaceLabScreen> {
  static const List<String> _clases = [
    'Alessandro',
    'Fernanda',
    'Iris',
    'Mauricio',
    'Roberto',
  ];
  static String _defaultEndpoint() {
    if (!kIsWeb) {
      return 'http://localhost:8502/v1/models/faces-model:predict';
    }
    if (Uri.base.port == 8085) {
      return 'http://localhost:8502/v1/models/faces-model:predict';
    }
    return '${Uri.base.origin}/v1/models/faces-model:predict';
  }

  final TextEditingController _urlController = TextEditingController(
    text: _defaultEndpoint(),
  );
  final ImagePicker _picker = ImagePicker();

  Uint8List? _imageBytes;
  String? _imageLabel;
  bool _isLoading = false;
  String? _predictedName;
  int? _predictedId;
  List<double>? _probabilities;
  double? _latencyMs;

  @override
  void dispose() {
    _urlController.dispose();
    super.dispose();
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? picked = await _picker.pickImage(source: source);
      if (picked == null) return;
      final bytes = await picked.readAsBytes();
      setState(() {
        _imageBytes = bytes;
        _imageLabel = picked.name;
        _predictedName = null;
        _predictedId = null;
        _probabilities = null;
      });
    } on PlatformException catch (e) {
      _showErrorDialog('No se pudo obtener la imagen: ${e.message}');
    } catch (e) {
      _showErrorDialog('Error al cargar imagen: $e');
    }
  }

  Future<void> _loadSampleAsset(String assetPath, String title) async {
    final ByteData data = await rootBundle.load(assetPath);
    setState(() {
      _imageBytes = data.buffer.asUint8List();
      _imageLabel = title;
      _predictedName = null;
      _predictedId = null;
      _probabilities = null;
    });
  }

  /// Convierte los bytes de imagen en un tensor [150][150][1] en escala de grises normalizado [0, 1].
  List<List<List<double>>> _processImageForFaceLab(Uint8List bytes) {
    final img.Image? decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw const FormatException('Formato de imagen no soportado.');
    }

    final img.Image resized = img.copyResizeCropSquare(
      decoded,
      size: 150,
      interpolation: img.Interpolation.linear,
    );

    return List.generate(
      150,
      (y) => List.generate(150, (x) {
        final pixel = resized.getPixel(x, y);
        final gray =
            (0.299 * pixel.r + 0.587 * pixel.g + 0.114 * pixel.b) / 255.0;
        return [double.parse(gray.toStringAsFixed(5))];
      }),
    );
  }

  Future<void> _predictFace() async {
    if (_imageBytes == null) return;

    setState(() {
      _isLoading = true;
    });

    final stopwatch = Stopwatch()..start();

    try {
      final processedImage = _processImageForFaceLab(_imageBytes!);
      final payload = {
        'instances': [processedImage],
      };

      final uri = Uri.parse(_urlController.text.trim());
      final response = await http.post(
        uri,
        headers: {'Content-Type': 'application/json;charset=UTF-8'},
        body: jsonEncode(payload),
      );
      stopwatch.stop();

      if (response.statusCode == 200) {
        final Map<String, dynamic> jsonPrediction = jsonDecode(response.body);
        final List<dynamic> rawPred =
            jsonPrediction['predictions'][0] as List<dynamic>;
        final List<double> probs =
            rawPred.map((e) => (e as num).toDouble()).toList();

        int maxIndex = 0;
        for (int i = 1; i < probs.length; i++) {
          if (probs[i] > probs[maxIndex]) {
            maxIndex = i;
          }
        }

        final String indexJson =
            await rootBundle.loadString('assets/json/index.json');
        final Map<String, dynamic> classMap = jsonDecode(indexJson);
        final String predictedPerson =
            (classMap[maxIndex.toString()] as List<dynamic>)[1].toString();

        if (!mounted) return;
        setState(() {
          _predictedId = maxIndex;
          _predictedName = predictedPerson;
          _probabilities = probs;
          _latencyMs = stopwatch.elapsedMicroseconds / 1000.0;
          _isLoading = false;
        });

        _showResultDialog(
          id: maxIndex,
          name: predictedPerson,
          confidence: probs[maxIndex] * 100.0,
        );
      } else {
        if (!mounted) return;
        setState(() => _isLoading = false);
        _showErrorDialog(
          'Código HTTP ${response.statusCode}: ${response.body}',
        );
      }
    } catch (e) {
      if (!mounted) return;
      setState(() => _isLoading = false);
      _showErrorDialog(
        'No se pudo conectar con TensorFlow Serving.\nVerifica la URL y que el contenedor esté activo.\n\nDetalle: $e',
      );
    }
  }

  void _showResultDialog({
    required int id,
    required String name,
    required double confidence,
  }) {
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Row(
          children: [
            Icon(Icons.verified_user, color: Colors.green),
            SizedBox(width: 8),
            Text('¡Predicción exitosa!'),
          ],
        ),
        content: Text(
          'ID de clase: $id\nPersona identificada: $name\nConfianza: ${confidence.toStringAsFixed(2)}%',
          style: const TextStyle(fontSize: 16),
        ),
        actions: [
          FilledButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('Confirmar'),
          ),
        ],
      ),
    );
  }

  void _showErrorDialog(String message) {
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Row(
          children: [
            Icon(Icons.error_outline, color: Colors.red),
            SizedBox(width: 8),
            Text('Error'),
          ],
        ),
        content: Text(message),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('Cerrar'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('FaceLab - TensorFlow Serving'),
        centerTitle: true,
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
      ),
      floatingActionButton: _imageBytes != null
          ? FloatingActionButton.extended(
              onPressed: _isLoading ? null : _predictFace,
              icon: _isLoading
                  ? const SizedBox(
                      width: 20,
                      height: 20,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : const Icon(Icons.send_rounded),
              label: Text(_isLoading ? 'Prediciendo...' : 'Predecir Rostro'),
            )
          : null,
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20),
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 620),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                TextField(
                  controller: _urlController,
                  decoration: const InputDecoration(
                    labelText: 'Endpoint TensorFlow Serving (:predict)',
                    helperText:
                        'Local: http://localhost:8502/v1/models/faces-model:predict | Render: https://<app>.onrender.com/v1/models/faces-model:predict',
                    prefixIcon: Icon(Icons.cloud_outlined),
                    border: OutlineInputBorder(),
                  ),
                ),
                const SizedBox(height: 20),
                Card(
                  elevation: 2,
                  clipBehavior: Clip.antiAlias,
                  child: Container(
                    height: 260,
                    color: Colors.grey.shade100,
                    alignment: Alignment.center,
                    child: _imageBytes != null
                        ? Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              ClipRRect(
                                borderRadius: BorderRadius.circular(12),
                                child: Image.memory(
                                  _imageBytes!,
                                  width: 180,
                                  height: 180,
                                  fit: BoxFit.cover,
                                ),
                              ),
                              if (_imageLabel != null) ...[
                                const SizedBox(height: 8),
                                Text(
                                  _imageLabel!,
                                  style: Theme.of(context).textTheme.bodySmall,
                                ),
                              ],
                            ],
                          )
                        : const Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              Icon(Icons.face_retouching_natural,
                                  size: 72, color: Colors.blueGrey),
                              SizedBox(height: 12),
                              Text('Selecciona una foto o una muestra de prueba'),
                            ],
                          ),
                  ),
                ),
                const SizedBox(height: 16),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  alignment: WrapAlignment.center,
                  children: [
                    ElevatedButton.icon(
                      onPressed: () => _pickImage(ImageSource.camera),
                      icon: const Icon(Icons.camera_alt_outlined),
                      label: const Text('Cámara'),
                    ),
                    ElevatedButton.icon(
                      onPressed: () => _pickImage(ImageSource.gallery),
                      icon: const Icon(Icons.photo_library_outlined),
                      label: const Text('Galería'),
                    ),
                    OutlinedButton.icon(
                      onPressed: () => _loadSampleAsset(
                        'assets/samples/alessandro_sample.jpg',
                        'Muestra: Alessandro',
                      ),
                      icon: const Icon(Icons.person_outline),
                      label: const Text('Muestra Alessandro'),
                    ),
                    OutlinedButton.icon(
                      onPressed: () => _loadSampleAsset(
                        'assets/samples/fernanda_sample.jpg',
                        'Muestra: Fernanda',
                      ),
                      icon: const Icon(Icons.person_outline),
                      label: const Text('Muestra Fernanda'),
                    ),
                    OutlinedButton.icon(
                      onPressed: () => _loadSampleAsset(
                        'assets/samples/iris_sample.jpg',
                        'Muestra: Iris',
                      ),
                      icon: const Icon(Icons.person_outline),
                      label: const Text('Muestra Iris'),
                    ),
                    OutlinedButton.icon(
                      onPressed: () => _loadSampleAsset(
                        'assets/samples/mauricio_sample.jpg',
                        'Muestra: Mauricio',
                      ),
                      icon: const Icon(Icons.person_outline),
                      label: const Text('Muestra Mauricio'),
                    ),
                    OutlinedButton.icon(
                      onPressed: () => _loadSampleAsset(
                        'assets/samples/roberto_sample.jpg',
                        'Muestra: Roberto',
                      ),
                      icon: const Icon(Icons.person_outline),
                      label: const Text('Muestra Roberto'),
                    ),
                  ],
                ),
                if (_predictedName != null && _probabilities != null) ...[
                  const SizedBox(height: 24),
                  Card(
                    color: Colors.green.shade50,
                    child: Padding(
                      padding: const EdgeInsets.all(16),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Resultado: $_predictedName (ID $_predictedId)',
                            style: Theme.of(context)
                                .textTheme
                                .titleLarge
                                ?.copyWith(fontWeight: FontWeight.bold),
                          ),
                          const SizedBox(height: 8),
                          for (int i = 0; i < _probabilities!.length; i++) ...[
                            Text(
                              '${_clases[i]} ($i): ${(_probabilities![i] * 100).toStringAsFixed(2)}%',
                            ),
                            LinearProgressIndicator(value: _probabilities![i]),
                            const SizedBox(height: 8),
                          ],
                          if (_latencyMs != null) ...[
                            const SizedBox(height: 8),
                            Text(
                              'Latencia REST: ${_latencyMs!.toStringAsFixed(1)} ms',
                              style: Theme.of(context).textTheme.bodySmall,
                            ),
                          ],
                        ],
                      ),
                    ),
                  ),
                ],
                const SizedBox(height: 72),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
