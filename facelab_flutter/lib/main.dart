import 'dart:convert';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'FaceLab',
      theme: ThemeData(
        primarySwatch: Colors.blue,
      ),
      home: const FaceScreen(),
    );
  }
}

class FaceScreen extends StatefulWidget {
  const FaceScreen({super.key});

  @override
  State<FaceScreen> createState() => _FaceScreenState();
}

class _FaceScreenState extends State<FaceScreen> {
  final TextEditingController _urlController = TextEditingController(
    text: kIsWeb && Uri.base.port != 8085
        ? '${Uri.base.origin}/v1/models/faces-model:predict'
        : 'https://facelab-maurihm.onrender.com/v1/models/faces-model:predict',
  );
  final ImagePicker _picker = ImagePicker();

  Uint8List? _imageBytes;
  bool _loading = false;
  String? _resultado;

  @override
  void dispose() {
    _urlController.dispose();
    super.dispose();
  }

  Future<void> getImage(ImageSource source) async {
    try {
      final picked = await _picker.pickImage(source: source);
      if (picked == null) return;
      final bytes = await picked.readAsBytes();
      setState(() {
        _imageBytes = bytes;
        _resultado = null;
      });
    } catch (e) {
      debugPrint('Error al seleccionar imagen: $e');
    }
  }

  List<List<List<double>>> processImage(Uint8List bytes) {
    final decoded = img.decodeImage(bytes);
    if (decoded == null) return [];

    final oriented = img.bakeOrientation(decoded);
    final resized = img.copyResizeCropSquare(oriented, size: 150);

    return List.generate(
      150,
      (y) => List.generate(150, (x) {
        final pixel = resized.getPixel(x, y);
        final gray =
            (0.299 * pixel.r + 0.587 * pixel.g + 0.114 * pixel.b) / 255.0;
        return [gray];
      }),
    );
  }

  Future<void> uploadImage() async {
    if (_imageBytes == null) return;

    setState(() => _loading = true);

    try {
      final processedImage = processImage(_imageBytes!);
      final res = await http.post(
        Uri.parse(_urlController.text.trim()),
        headers: {'Content-Type': 'application/json;charset=UTF-8'},
        body: jsonEncode({
          'instances': [processedImage],
        }),
      );

      if (res.statusCode == 200) {
        final jsonPrediction = jsonDecode(res.body);
        final pred = (jsonPrediction['predictions'][0] as List)
            .map((e) => (e as num).toDouble())
            .toList();

        int maxIndex = 0;
        for (int i = 1; i < pred.length; i++) {
          if (pred[i] > pred[maxIndex]) maxIndex = i;
        }

        final value = await rootBundle.loadString('assets/json/index.json');
        final datos = jsonDecode(value);
        final nombre = datos[maxIndex.toString()][1];
        final porcentaje = (pred[maxIndex] * 100).toStringAsFixed(2);

        if (!mounted) return;
        setState(() {
          _resultado = '$nombre ($porcentaje%)';
          _loading = false;
        });

        showDialog<void>(
          context: context,
          builder: (ctx) => AlertDialog(
            title: const Text('Prediccion'),
            content: Text('ID: $maxIndex\nResultado: $nombre ($porcentaje%)'),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(ctx),
                child: const Text('Aceptar'),
              ),
            ],
          ),
        );
      } else {
        if (!mounted) return;
        setState(() => _loading = false);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Error HTTP ${res.statusCode}')),
        );
      }
    } catch (e) {
      if (!mounted) return;
      setState(() => _loading = false);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Error de conexion: $e')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('FaceLab'),
      ),
      floatingActionButton: _imageBytes != null
          ? FloatingActionButton(
              onPressed: _loading ? null : uploadImage,
              child: _loading
                  ? const CircularProgressIndicator(color: Colors.white)
                  : const Icon(Icons.send),
            )
          : null,
      body: Padding(
        padding: const EdgeInsets.all(20),
        child: Center(
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              SizedBox(
                width: 450,
                child: TextField(
                  controller: _urlController,
                  decoration: const InputDecoration(
                    labelText: 'URL del modelo',
                    border: OutlineInputBorder(),
                  ),
                ),
              ),
              const SizedBox(height: 24),
              _imageBytes != null
                  ? Image.memory(
                      _imageBytes!,
                      width: 240,
                      height: 240,
                      fit: BoxFit.cover,
                    )
                  : const Icon(Icons.person, size: 120, color: Colors.grey),
              const SizedBox(height: 20),
              if (_resultado != null) ...[
                Text(
                  'Resultado: $_resultado',
                  style: const TextStyle(
                    fontSize: 20,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: 16),
              ],
              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  ElevatedButton.icon(
                    onPressed: () => getImage(ImageSource.camera),
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('Camara'),
                  ),
                  const SizedBox(width: 16),
                  ElevatedButton.icon(
                    onPressed: () => getImage(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Galeria'),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }
}
