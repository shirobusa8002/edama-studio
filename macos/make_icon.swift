import AppKit
import Foundation

let size = NSSize(width: 1024, height: 1024)
let image = NSImage(size: size)
image.lockFocus()
let background = NSBezierPath(roundedRect: NSRect(origin: .zero, size: size), xRadius: 220, yRadius: 220)
NSGradient(starting: NSColor(calibratedRed: 0.08, green: 0.27, blue: 0.24, alpha: 1),
           ending: NSColor(calibratedRed: 0.04, green: 0.13, blue: 0.16, alpha: 1))!.draw(in: background, angle: 55)
let stem = NSBezierPath()
stem.lineWidth = 32
stem.lineCapStyle = .round
stem.move(to: NSPoint(x: 292, y: 235))
stem.curve(to: NSPoint(x: 738, y: 774), controlPoint1: NSPoint(x: 429, y: 329), controlPoint2: NSPoint(x: 554, y: 584))
NSColor(calibratedRed: 0.82, green: 0.94, blue: 0.77, alpha: 1).setStroke()
stem.stroke()
let leaf1 = NSBezierPath()
leaf1.move(to: NSPoint(x: 486, y: 481))
leaf1.curve(to: NSPoint(x: 286, y: 665), controlPoint1: NSPoint(x: 350, y: 460), controlPoint2: NSPoint(x: 272, y: 535))
leaf1.curve(to: NSPoint(x: 486, y: 481), controlPoint1: NSPoint(x: 427, y: 672), controlPoint2: NSPoint(x: 499, y: 610))
NSColor(calibratedRed: 0.49, green: 0.78, blue: 0.61, alpha: 1).setFill()
leaf1.fill()
let leaf2 = NSBezierPath()
leaf2.move(to: NSPoint(x: 541, y: 568))
leaf2.curve(to: NSPoint(x: 792, y: 648), controlPoint1: NSPoint(x: 559, y: 735), controlPoint2: NSPoint(x: 690, y: 752))
leaf2.curve(to: NSPoint(x: 541, y: 568), controlPoint1: NSPoint(x: 733, y: 531), controlPoint2: NSPoint(x: 641, y: 511))
NSColor(calibratedRed: 0.70, green: 0.89, blue: 0.70, alpha: 1).setFill()
leaf2.fill()
image.unlockFocus()
guard CommandLine.arguments.count == 2,
      let tiff = image.tiffRepresentation,
      let bitmap = NSBitmapImageRep(data: tiff),
      let png = bitmap.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
