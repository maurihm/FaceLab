import 'package:flutter_test/flutter_test.dart';
import 'package:facelab_flutter/main.dart';

void main() {
  testWidgets('FaceLab screen renders title and sample buttons', (WidgetTester tester) async {
    await tester.pumpWidget(const FaceLabApp());

    expect(find.text('FaceLab - TensorFlow Serving'), findsOneWidget);
    expect(find.text('Muestra Alessandro'), findsOneWidget);
    expect(find.text('Muestra Fernanda'), findsOneWidget);
    expect(find.text('Muestra Iris'), findsOneWidget);
    expect(find.text('Muestra Mauricio'), findsOneWidget);
    expect(find.text('Muestra Roberto'), findsOneWidget);
  });
}
