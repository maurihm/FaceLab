import 'package:flutter_test/flutter_test.dart';
import 'package:facelab_flutter/main.dart';

void main() {
  testWidgets('FaceLab screen renders', (WidgetTester tester) async {
    await tester.pumpWidget(const MyApp());
    expect(find.text('FaceLab'), findsOneWidget);
  });
}
