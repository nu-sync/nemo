//! A small drawing vocabulary shared by the waveform families. Designs place
//! marks and contours in points around a center line. Whole contours paint in
//! the order they are drawn. Marks of one color and stroke paint together,
//! where a design first uses them.
use super::*;
use std::f64::consts::TAU;

/// Height of the loudest contour above or below the center line.
pub(super) const REACH: f64 = 13.;
/// Half the height of the lane. Only the lane redraws between frames.
const EDGE: f64 = 15.;
/// Core Graphics slows down sharply as a path grows. A few hundred dots draw
/// about four times faster when each path stops near this many elements.
const CROWDED: isize = 24;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Role {
    Wave,
    Echo,
    Text,
}

/// One of the palette's drawing colors at a chosen opacity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Ink(Role, f64);

pub(super) const WAVE: Ink = Ink(Role::Wave, 1.);
pub(super) const ECHO: Ink = Ink(Role::Echo, 1.);
pub(super) const TEXT: Ink = Ink(Role::Text, 1.);
pub(super) const TINT: Ink = Ink(Role::Echo, 0.34);

impl Ink {
    pub(super) const fn fade(self, opacity: f64) -> Self {
        Self(self.0, opacity)
    }

    fn color(self, style: &shapes::ShapeStyle) -> Retained<NSColor> {
        let solid = match self.0 {
            Role::Wave => &style.wave,
            Role::Echo => &style.echo,
            Role::Text => &style.ink,
        };
        if self.1 == 1. {
            solid.clone()
        } else {
            solid.colorWithAlphaComponent(self.1)
        }
    }
}

/// Alternate between the two trace colors.
pub(super) const fn either(first: bool) -> Ink {
    if first { WAVE } else { ECHO }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Brush {
    Fill,
    /// Leave holes where an outline encloses another.
    Cutout,
    /// Blend into a second color from left to right.
    Blend(Ink),
    Stroke(f64),
    /// Stroke with square ends and sharp corners.
    Corners(f64),
}

struct Layer {
    ink: Ink,
    brush: Brush,
    /// Marks share a path. A whole contour has a path of its own.
    marks: bool,
    path: Retained<NSBezierPath>,
}

/// Which moment each horizontal position shows.
#[derive(Clone, Copy, Debug)]
pub(super) enum Time {
    /// The newest sound enters on the right and moves left.
    Scroll,
    /// The newest sound starts in the middle and spreads to both sides.
    Center,
}
pub(super) use Time::*;

/// Seconds shown across the lane when scrolling, and twice the seconds shown
/// in each half when sound starts in the middle.
type Span = (f64, f64);
const CONTOUR: Span = (0.72, 1.2);
const MARKS: Span = (0.78, 1.1);

impl Time {
    fn age(self, t: f64, (scroll, halves): Span) -> f64 {
        match self {
            Self::Scroll => (1. - t) * scroll,
            Self::Center => (t - 0.5).abs() * halves,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Mark {
    pub(super) i: usize,
    pub(super) x: f64,
    /// Position from 0 to 1 across the lane, and the space for one mark.
    pub(super) t: f64,
    pub(super) w: f64,
    pub(super) age: f64,
    /// 1 in the middle of the lane, falling to about half at both ends.
    pub(super) ease: f64,
    /// Loudness from 0 to 1 after easing.
    pub(super) level: f64,
}

impl Mark {
    pub(super) const fn even(self) -> bool {
        self.i.is_multiple_of(2)
    }

    /// A fixed, evenly spread value from 0 to 1 for scattered marks. Each
    /// salt gives an independent sequence.
    pub(super) fn scatter(self, salt: usize) -> f64 {
        const STEPS: [f64; 4] = [0.618_034, 0.754_878, 0.569_840, 0.414_214];
        ((self.i + 1) as f64 * STEPS[salt % 4] + (salt / 4) as f64 * 0.377).fract()
    }
}

/// A closed outline on a unit grid: its start, then cubic segments.
pub(super) type Outline = ([f64; 2], &'static [[f64; 6]]);

/// A weighted sum of two contours.
pub(super) fn mix(a: &Trace, b: &Trace, first: f64, second: f64) -> Trace {
    std::array::from_fn(|i| a[i] * first + b[i] * second)
}

fn placement(
    (x, y): (f64, f64),
    (sx, sy): (f64, f64),
    turn: f64,
) -> impl Fn(f64, f64) -> (f64, f64) {
    let (sin, cos) = turn.sin_cos();
    move |u, v| {
        let (u, v) = (u * sx, v * sy);
        (x + u * cos - v * sin, y + u * sin + v * cos)
    }
}

pub(super) struct Pen<'a> {
    pub(super) meter: &'a meter::Meter,
    pub(super) left: f64,
    pub(super) width: f64,
    mid: f64,
    layers: Vec<Layer>,
}

fn position(i: usize) -> f64 {
    i as f64 / (N - 1) as f64
}

/// Read a contour at a position from 0 to 1.
pub(super) fn at(y: &Trace, t: f64) -> f64 {
    let x = t.clamp(0., 1.) * (N - 1) as f64;
    let i = (x as usize).min(N - 2);
    y[i] + (y[i + 1] - y[i]) * (x - i as f64)
}

impl<'a> Pen<'a> {
    pub(super) fn new(meter: &'a meter::Meter, left: f64, width: f64, mid: f64) -> Self {
        Self {
            meter,
            left,
            width,
            mid,
            layers: Vec::with_capacity(8),
        }
    }

    pub(super) fn paint(&self, style: &shapes::ShapeStyle) {
        for layer in &self.layers {
            let path = &layer.path;
            let color = layer.ink.color(style);
            match layer.brush {
                Brush::Fill | Brush::Cutout => {
                    color.setFill();
                    path.fill();
                }
                Brush::Blend(end) => {
                    if let Some(blend) = NSGradient::initWithStartingColor_endingColor(
                        NSGradient::alloc(),
                        &color,
                        &end.color(style),
                    ) {
                        blend.drawInBezierPath_angle(path, 0.);
                    }
                }
                Brush::Stroke(_) | Brush::Corners(_) => {
                    color.setStroke();
                    path.stroke();
                }
            }
        }
    }

    /// The shared path for separate marks. They look the same split over
    /// several paths, so a crowded one continues in another directly above it.
    fn layer(&mut self, ink: Ink, brush: Brush) -> Retained<NSBezierPath> {
        match self.shared(ink, brush) {
            Some(i) if self.layers[i].path.elementCount() < CROWDED => self.layers[i].path.clone(),
            Some(i) => self.insert(i + 1, ink, brush, true),
            None => self.next(ink, brush, true),
        }
    }

    /// One path for marks that touch, or overlap in a faded color. A second
    /// path would show where they meet.
    fn seamless(&mut self, ink: Ink, brush: Brush) -> Retained<NSBezierPath> {
        match self.shared(ink, brush) {
            Some(i) => self.layers[i].path.clone(),
            None => self.next(ink, brush, true),
        }
    }

    fn shared(&self, ink: Ink, brush: Brush) -> Option<usize> {
        self.layers
            .iter()
            .rposition(|layer| layer.marks && layer.ink == ink && layer.brush == brush)
    }

    /// A new path on top of everything drawn so far.
    fn next(&mut self, ink: Ink, brush: Brush, marks: bool) -> Retained<NSBezierPath> {
        self.insert(self.layers.len(), ink, brush, marks)
    }

    fn insert(&mut self, at: usize, ink: Ink, brush: Brush, marks: bool) -> Retained<NSBezierPath> {
        let path = NSBezierPath::bezierPath();
        path.setLineCapStyle(NSLineCapStyle::Round);
        path.setLineJoinStyle(NSLineJoinStyle::Round);
        match brush {
            Brush::Stroke(weight) => path.setLineWidth(weight),
            Brush::Corners(weight) => {
                path.setLineWidth(weight);
                path.setLineCapStyle(NSLineCapStyle::Butt);
                path.setLineJoinStyle(NSLineJoinStyle::Miter);
            }
            Brush::Cutout => path.setWindingRule(NSWindingRule::EvenOdd),
            Brush::Fill | Brush::Blend(_) => {}
        }
        let layer = Layer {
            ink,
            brush,
            marks,
            path: path.clone(),
        };
        self.layers.insert(at, layer);
        path
    }

    fn point(&self, (x, y): (f64, f64)) -> NSPoint {
        NSPoint::new(x, self.mid + y)
    }

    fn area(&self, x: f64, y: f64, rx: f64, ry: f64) -> NSRect {
        NSRect::new(self.point((x - rx, y - ry)), NSSize::new(2. * rx, 2. * ry))
    }

    // Filled marks

    pub(super) fn oval(&mut self, ink: Ink, x: f64, y: f64, rx: f64, ry: f64) {
        let area = self.area(x, y, rx, ry);
        self.layer(ink, Brush::Fill)
            .appendBezierPathWithOvalInRect(area);
    }

    pub(super) fn dot(&mut self, ink: Ink, x: f64, y: f64, r: f64) {
        self.oval(ink, x, y, r, r);
    }

    /// A dot that merges with its neighbors, even in a faded color.
    pub(super) fn puff(&mut self, ink: Ink, x: f64, y: f64, r: f64) {
        let area = self.area(x, y, r, r);
        self.seamless(ink, Brush::Fill)
            .appendBezierPathWithOvalInRect(area);
    }

    /// A rectangle with rounded corners.
    pub(super) fn tile(&mut self, ink: Ink, x: f64, y: f64, (w, h): (f64, f64), r: f64) {
        let area = self.area(x, y, w * 0.5, h * 0.5);
        let r = r.min(w * 0.5).min(h * 0.5);
        self.layer(ink, Brush::Fill)
            .appendBezierPathWithRoundedRect_xRadius_yRadius(area, r, r);
    }

    /// A vertical bar with round ends, or a horizontal one if it is wider.
    pub(super) fn bar(&mut self, ink: Ink, x: f64, from: f64, to: f64, w: f64) {
        let h = (to - from).abs();
        self.tile(ink, x, (from + to) * 0.5, (w, h), w.min(h) * 0.5);
    }

    /// A bar with square ends.
    pub(super) fn block(&mut self, ink: Ink, x: f64, from: f64, to: f64, w: f64) {
        let area = self.area(x, (from + to) * 0.5, w * 0.5, (to - from).abs() * 0.5);
        self.seamless(ink, Brush::Fill)
            .appendBezierPathWithRect(area);
    }

    pub(super) fn poly(&mut self, ink: Ink, points: &[(f64, f64)]) {
        let path = self.layer(ink, Brush::Fill);
        self.connect(&path, points);
        path.closePath();
    }

    /// Place a polygon, scaled separately in each direction, then turned.
    pub(super) fn shard(
        &mut self,
        ink: Ink,
        points: &[[f64; 2]],
        center: (f64, f64),
        scale: (f64, f64),
        turn: f64,
    ) {
        let place = placement(center, scale, turn);
        let points: Vec<_> = points.iter().map(|p| place(p[0], p[1])).collect();
        self.poly(ink, &points);
    }

    /// Place a curved outline, scaled separately in each direction, then turned.
    pub(super) fn stamp(
        &mut self,
        ink: Ink,
        (start, segments): &Outline,
        center: (f64, f64),
        scale: (f64, f64),
        turn: f64,
    ) {
        let place = placement(center, scale, turn);
        let path = self.layer(ink, Brush::Fill);
        path.moveToPoint(self.point(place(start[0], start[1])));
        for s in *segments {
            path.curveToPoint_controlPoint1_controlPoint2(
                self.point(place(s[4], s[5])),
                self.point(place(s[0], s[1])),
                self.point(place(s[2], s[3])),
            );
        }
        path.closePath();
    }

    /// A solid strip with round holes. Each hole is an x position and radius.
    pub(super) fn tape(&mut self, ink: Ink, half: f64, holes: &[(f64, f64)]) {
        let path = self.seamless(ink, Brush::Cutout);
        let strip = self.area(self.left + self.width * 0.5, 0., self.width * 0.5, half);
        path.appendBezierPathWithRoundedRect_xRadius_yRadius(strip, 3., 3.);
        for &(x, r) in holes {
            path.appendBezierPathWithOvalInRect(self.area(x, 0., r, r));
        }
    }

    // Stroked marks

    fn connect(&self, path: &NSBezierPath, points: &[(f64, f64)]) {
        let mut points: Vec<_> = points.iter().map(|&p| self.point(p)).collect();
        if let [first, rest @ ..] = points.as_mut_slice() {
            path.moveToPoint(*first);
            // SAFETY: The points stay initialized for the synchronous append.
            unsafe {
                path.appendBezierPathWithPoints_count(rest.as_mut_ptr(), rest.len() as isize);
            }
        }
    }

    pub(super) fn line(&mut self, ink: Ink, weight: f64, mut points: &[(f64, f64)]) {
        const RUN: usize = 12;
        // Round ends hide where a long solid line continues in another path.
        while ink.1 == 1. && points.len() > RUN + 1 {
            let path = self.layer(ink, Brush::Stroke(weight));
            self.connect(&path, &points[..=RUN]);
            points = &points[RUN..];
        }
        let path = self.layer(ink, Brush::Stroke(weight));
        self.connect(&path, points);
    }

    /// Straight segments with square corners and ends.
    pub(super) fn corners(&mut self, ink: Ink, weight: f64, points: &[(f64, f64)]) {
        let path = self.seamless(ink, Brush::Corners(weight));
        self.connect(&path, points);
    }

    pub(super) fn ring(&mut self, ink: Ink, weight: f64, x: f64, y: f64, rx: f64, ry: f64) {
        let area = self.area(x, y, rx, ry);
        self.layer(ink, Brush::Stroke(weight))
            .appendBezierPathWithOvalInRect(area);
    }

    /// An outlined bar with round ends.
    pub(super) fn tube(&mut self, ink: Ink, weight: f64, x: f64, half: f64, w: f64) {
        let area = self.area(x, 0., w * 0.5, half);
        let r = w.min(2. * half) * 0.5;
        self.layer(ink, Brush::Stroke(weight))
            .appendBezierPathWithRoundedRect_xRadius_yRadius(area, r, r);
    }

    /// A smooth stroke through two control points.
    pub(super) fn bend(&mut self, ink: Ink, weight: f64, points: [(f64, f64); 4]) {
        let [start, a, b, end] = points.map(|p| self.point(p));
        let path = self.layer(ink, Brush::Stroke(weight));
        path.moveToPoint(start);
        path.curveToPoint_controlPoint1_controlPoint2(end, a, b);
    }

    /// Part of a circle, counterclockwise between two angles in degrees.
    pub(super) fn arc(&mut self, ink: Ink, weight: f64, x: f64, y: f64, r: f64, angles: [f64; 2]) {
        let path = self.layer(ink, Brush::Stroke(weight));
        let start = angles[0].to_radians();
        path.moveToPoint(self.point((x + r * start.cos(), y + r * start.sin())));
        path.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle(
            self.point((x, y)),
            r,
            angles[0],
            angles[1],
        );
    }

    // Rows of marks

    fn mark(&self, time: Time, i: usize, t: f64, w: f64) -> Mark {
        let age = time.age(t, MARKS);
        let ease = 0.53 + 0.47 * (PI * t).sin();
        Mark {
            i,
            x: self.left + t * self.width,
            t,
            w,
            age,
            ease,
            level: self.meter.at(age) * ease,
        }
    }

    /// Evenly spaced marks, including one at each end of the lane.
    pub(super) fn columns(&mut self, time: Time, pitch: f64, draw: &dyn Fn(&mut Self, Mark)) {
        let steps = 2 * ((self.width / (2. * pitch)).round() as usize).max(1);
        for i in 0..=steps {
            let mark = self.mark(time, i, i as f64 / steps as f64, self.width / steps as f64);
            draw(self, mark);
        }
    }

    /// The same positions as columns, joined into one line by the caller.
    pub(super) fn points(&self, pitch: f64, y: &dyn Fn(Mark) -> f64) -> Vec<(f64, f64)> {
        let steps = 2 * ((self.width / (2. * pitch)).round() as usize).max(1);
        (0..=steps)
            .map(|i| {
                self.mark(
                    Scroll,
                    i,
                    i as f64 / steps as f64,
                    self.width / steps as f64,
                )
            })
            .map(|m| (m.x, y(m)))
            .collect()
    }

    /// Equal cells for marks with a width of their own. A mark that fits in
    /// its cell never crosses the end of the lane.
    pub(super) fn cells(&mut self, time: Time, pitch: f64, draw: &dyn Fn(&mut Self, Mark)) {
        let count = ((self.width / pitch).round() as usize).max(1);
        for i in 0..count {
            let t = (i as f64 + 0.5) / count as f64;
            let mark = self.mark(time, i, t, self.width / count as f64);
            draw(self, mark);
        }
    }

    // Contours

    /// Sample one value per horizontal step, scaled to points. The taper
    /// returns both ends to the center line.
    pub(super) fn sample(
        &self,
        time: Time,
        smoothing: usize,
        value: &dyn Fn(&meter::Meter, f64) -> f64,
    ) -> Trace {
        let mut y: Trace = std::array::from_fn(|i| {
            let t = position(i);
            REACH * taper(t) * value(self.meter, time.age(t, CONTOUR))
        });
        smooth(&mut y, smoothing);
        y
    }

    /// The signed contour of speech, optionally delayed.
    pub(super) fn voice(&self, delay: f64, span: f64, smoothing: usize) -> Trace {
        self.sample(Scroll, smoothing, &|m, age| m.trace(age + delay, span))
    }

    /// The loudness of speech, optionally delayed. Never below the center.
    pub(super) fn loudness(&self, delay: f64, smoothing: usize) -> Trace {
        self.sample(Scroll, smoothing, &|m, age| m.at(age + delay))
    }

    /// A still pattern of waves that only speech can swing.
    pub(super) fn swing(&self, height: &Trace, wavelength: f64, phase: f64) -> Trace {
        std::array::from_fn(|i| {
            height[i] * (TAU * position(i) * self.width / wavelength + phase).sin()
        })
    }

    /// Points along a contour between two positions, with exact ends.
    fn span(&self, y: &Trace, from: f64, to: f64) -> Vec<(f64, f64)> {
        let (from, to) = (from.max(0.), to.min(1.));
        let end = (N - 1) as f64;
        let inside = (from * end) as usize + 1..(to * end).ceil() as usize;
        std::iter::once(from)
            .chain(inside.map(position))
            .chain(std::iter::once(to))
            .map(|t| (self.left + self.width * t, at(y, t)))
            .collect()
    }

    pub(super) fn curve(&mut self, ink: Ink, weight: f64, y: &Trace) {
        let edge = EDGE - weight * 0.5;
        let y = y.map(|y| y.clamp(-edge, edge));
        let path = self.next(ink, Brush::Stroke(weight), false);
        self.connect(&path, &self.span(&y, 0., 1.));
    }

    /// A short piece of a contour around a mark. Its place never depends on
    /// the length of the contour, so dashes don't crawl as you speak.
    pub(super) fn dash(&mut self, ink: Ink, weight: f64, y: &Trace, m: Mark, length: f64) {
        let half = 0.5 * length / self.width;
        self.line(ink, weight, &self.span(y, m.t - half, m.t + half));
    }

    /// A piece as wide as its cell, with square ends so neighbors touch.
    pub(super) fn stripe(&mut self, ink: Ink, weight: f64, y: &Trace, m: Mark) {
        let half = 0.5 * m.w / self.width;
        self.corners(ink, weight, &self.span(y, m.t - half, m.t + half));
    }

    fn enclose(&self, path: &NSBezierPath, a: &Trace, b: &Trace, from: f64, to: f64) {
        let mut points = self.span(a, from, to);
        points.extend(self.span(b, from, to).into_iter().rev());
        self.connect(path, &points);
        path.closePath();
    }

    /// Fill between two contours.
    pub(super) fn fill(&mut self, ink: Ink, a: &Trace, b: &Trace) {
        let path = self.next(ink, Brush::Fill, false);
        self.enclose(&path, a, b, 0., 1.);
    }

    /// Fill between two contours within one cell.
    pub(super) fn slice(&mut self, ink: Ink, a: &Trace, b: &Trace, m: Mark) {
        let half = 0.5 * m.w / self.width;
        let path = self.seamless(ink, Brush::Fill);
        self.enclose(&path, a, b, m.t - half, m.t + half);
    }

    /// Fill between two contours, blending colors from left to right.
    pub(super) fn blend(&mut self, old: Ink, new: Ink, a: &Trace, b: &Trace) {
        let path = self.next(old, Brush::Blend(new), false);
        self.enclose(&path, a, b, 0., 1.);
    }
}

#[cfg(test)]
impl Pen<'_> {
    /// Colors and points in painting order, for comparing two drawings.
    pub(super) fn numbers(&self) -> Vec<f64> {
        let mut numbers = Vec::new();
        for Layer { ink, path, .. } in &self.layers {
            numbers.extend([f64::from(ink.0 as u8), ink.1]);
            for i in 0..path.elementCount() {
                let mut points = [NSPoint::new(0., 0.); 3];
                // SAFETY: A path element has at most three points.
                unsafe { path.elementAtIndex_associatedPoints(i, points.as_mut_ptr()) };
                numbers.extend(points.iter().flat_map(|p| [p.x, p.y]));
            }
        }
        numbers
    }

    /// Everything painted, including half the width of each stroke.
    pub(super) fn extent(&self) -> (NSPoint, NSPoint) {
        let mut low = NSPoint::new(f64::INFINITY, f64::INFINITY);
        let mut high = NSPoint::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for Layer { brush, path, .. } in &self.layers {
            // An empty path has no bounds.
            if path.isEmpty() {
                continue;
            }
            let margin = match brush {
                Brush::Stroke(weight) | Brush::Corners(weight) => weight * 0.5,
                Brush::Fill | Brush::Cutout | Brush::Blend(_) => 0.,
            };
            let (from, to) = (path.bounds().min(), path.bounds().max());
            low = NSPoint::new(low.x.min(from.x - margin), low.y.min(from.y - margin));
            high = NSPoint::new(high.x.max(to.x + margin), high.y.max(to.y + margin));
        }
        (low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_share_a_path_and_contours_never_cut_holes_in_them() {
        let meter = meter::Meter::default();
        let mut pen = Pen::new(&meter, 0., 100., 0.);
        let (top, bottom) = ([2.; N], [-2.; N]);
        pen.fill(WAVE, &top, &bottom);
        pen.dot(WAVE, 20., 0., 4.);
        pen.dot(WAVE, 60., 0., 4.);
        pen.fill(WAVE, &bottom, &top);
        pen.dot(ECHO, 20., 0., 2.);
        let marks: Vec<_> = pen.layers.iter().map(|layer| layer.marks).collect();
        assert_eq!(marks, [false, true, false, true]);
    }

    #[test]
    fn a_crowded_path_continues_without_changing_the_painting_order() {
        let meter = meter::Meter::default();
        let mut pen = Pen::new(&meter, 0., 100., 0.);
        for i in 0..60 {
            pen.dot(WAVE, f64::from(i), 0., 1.);
            pen.dot(ECHO, f64::from(i), 0., 0.5);
            pen.puff(TINT, f64::from(i), 5., 1.);
        }
        let inks: Vec<_> = pen.layers.iter().map(|layer| layer.ink).collect();
        let split = inks.iter().filter(|&&ink| ink == WAVE).count();
        assert!(
            split > 1
                && pen
                    .layers
                    .iter()
                    .all(|l| l.ink == TINT || l.path.elementCount() < 110)
        );
        let expected = [vec![WAVE; split], vec![ECHO; split], vec![TINT]].concat();
        assert_eq!(inks, expected);
    }
}
