// gl_window: an on-screen OpenGL context, as a windowed GL app makes one. It opens a 256x256
// window holding an NSOpenGLView, clears it to (64, 128, 191) and draws a green triangle in
// it each frame, swaps, and after N frames (default 120) reads the back buffer's centre and a
// corner with glReadPixels, prints the renderer and the two pixels, and exits.
//   gl_window [-l] [-c] [-r] [-b WxH] [-w] [-n FRAMES] [-t SECONDS]
//     -l   the view is layer-backed (wantsLayer, wantsBestResolutionOpenGLSurface), as an app
//          linked against a current SDK gets: CoreAnimation presents its frames;
//          without -l the window's surface is the context's drawable (CGL's surface path)
//     -c   a 3.2 core profile context (default legacy)
//     -r   at the middle frame the window's content resizes to 320x200, so the frames after it
//          and the read draw at the new size
//     -b   the drawable's backing is WxH pixels whatever the view's size
//          (kCGLCPSurfaceBackingSize), as a game draws at a lower resolution than its window's:
//          the frames and the read are at that size, and the system scales them to the view, so
//          the triangle still spans the middle half of the window
//     -w   a second after the last frame, reads the window's content as the window server
//          composites it and prints where the triangle's green lies in it: "shown: pass" where
//          that is the content's middle half
//     -n   frames to draw
//     -t   seconds to keep the window open after the last frame (default 2), for a screen grab
// It prints the pixel format's renderer ID, GL_RENDERER and GL_VERSION, each frame's
// glGetError where it is not 0, the time per frame, and "window: pass" where the centre reads
// (0, 255, 0) and the corner (64, 128, 191). It must run in a GUI session (from SSH,
// `launchctl asuser $(id -u) ./gl_window`).
// Our own code.
#define GL_SILENCE_DEPRECATION 1
#import <Cocoa/Cocoa.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl3.h>
#include <dlfcn.h>
#include <getopt.h>
#include <mach/mach_time.h>

static BOOL gLayer = NO, gCore = NO, gResize = NO, gShown = NO;
static GLint gBacking[2] = {0, 0};
static int gFrames = 120;
static double gHold = 2;

static GLuint compile(GLenum type, const char *src) {
	GLuint s = glCreateShader(type);
	glShaderSource(s, 1, &src, NULL);
	glCompileShader(s);
	GLint ok = 0;
	glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		char log[1024];
		glGetShaderInfoLog(s, sizeof log, NULL, log);
		printf("shader: %s\n", log);
	}
	return s;
}

@interface GLWView : NSOpenGLView
@property GLuint program, vao, vbo;
@property int frameIndex;
@end

@implementation GLWView
- (void)prepareOpenGL {
	[super prepareOpenGL];
	GLint swap = 1;
	[self.openGLContext setValues:&swap forParameter:NSOpenGLContextParameterSwapInterval];
	if (gBacking[0]) {
		CGLContextObj cgl = self.openGLContext.CGLContextObj;
		CGLError set = CGLSetParameter(cgl, kCGLCPSurfaceBackingSize, gBacking);
		CGLError on = CGLEnable(cgl, kCGLCESurfaceBackingSize);
		printf("backing size %dx%d: set %d, enable %d\n", gBacking[0], gBacking[1], set, on);
	}
	printf("GL_RENDERER %s\nGL_VERSION %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
	const char *vs = gCore ? "#version 150\nin vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }\n"
	                       : "#version 120\nattribute vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
	const char *fs = gCore ? "#version 150\nuniform vec4 c; out vec4 o; void main() { o = c; }\n"
	                       : "#version 120\nuniform vec4 c; void main() { gl_FragColor = c; }\n";
	GLuint p = glCreateProgram();
	glAttachShader(p, compile(GL_VERTEX_SHADER, vs));
	glAttachShader(p, compile(GL_FRAGMENT_SHADER, fs));
	glBindAttribLocation(p, 0, "p");
	glLinkProgram(p);
	self.program = p;
	const float v[6] = {-0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f};
	GLuint vbo = 0, vao = 0;
	if (gCore) {
		glGenVertexArrays(1, &vao);
		glBindVertexArray(vao);
	}
	glGenBuffers(1, &vbo);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
	glEnableVertexAttribArray(0);
	glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
	self.vbo = vbo;
	self.vao = vao;
}

- (void)drawRect:(NSRect)rect {
	[self.openGLContext makeCurrentContext];
	NSRect px = [self convertRectToBacking:self.bounds];
	if (gBacking[0]) px.size = NSMakeSize(gBacking[0], gBacking[1]);
	if (self.frameIndex == 0) {
		GLint first[4] = {0};
		glGetIntegerv(GL_VIEWPORT, first);
		printf("first viewport %dx%d, framebuffer status 0x%x\n", first[2], first[3],
		       glCheckFramebufferStatus(GL_FRAMEBUFFER));
	}
	glViewport(0, 0, (GLsizei)px.size.width, (GLsizei)px.size.height);
	glClearColor(64 / 255.0f, 128 / 255.0f, 191 / 255.0f, 1);
	glClear(GL_COLOR_BUFFER_BIT);
	glUseProgram(self.program);
	glUniform4f(glGetUniformLocation(self.program, "c"), 0, 1, 0, 1);
	glDrawArrays(GL_TRIANGLES, 0, 3);
	GLenum e = glGetError();
	if (e) printf("frame %d: glGetError 0x%x\n", self.frameIndex, e);
	if (self.frameIndex == gFrames - 1) {
		glFinish();
		uint8_t centre[4] = {0}, corner[4] = {0};
		glReadPixels((GLint)px.size.width / 2, (GLint)px.size.height / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, centre);
		glReadPixels(2, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, corner);
		BOOL ok = centre[0] == 0 && centre[1] == 255 && centre[2] == 0 && corner[0] == 64 && corner[1] == 128 &&
		          corner[2] == 191;
		printf("back buffer %gx%g: centre (%u, %u, %u, %u), corner (%u, %u, %u, %u)\nwindow: %s\n", px.size.width,
		       px.size.height, centre[0], centre[1], centre[2], centre[3], corner[0], corner[1], corner[2], corner[3],
		       ok ? "pass" : "FAIL");
	}
	[self.openGLContext flushBuffer];
}
@end

// Where the green lies in the window's own picture, which a process may read of its own windows
// without a screen recording's permission. CGWindowListCreateImage is in no SDK from macOS 15 on,
// and still in the system's CoreGraphics.
static void shown(NSWindow *window) {
	typedef CGImageRef (*Create)(CGRect, CGWindowListOption, CGWindowID, CGWindowImageOption);
	Create create = (Create)dlsym(RTLD_DEFAULT, "CGWindowListCreateImage");
	CGImageRef image = create ? create(CGRectNull, kCGWindowListOptionIncludingWindow, (CGWindowID)window.windowNumber,
	                                   kCGWindowImageBoundsIgnoreFraming | kCGWindowImageNominalResolution)
	                          : NULL;
	if (!image) {
		printf("shown: no picture of the window\n");
		return;
	}
	const int w = (int)CGImageGetWidth(image), h = (int)CGImageGetHeight(image);
	const int cw = (int)window.contentView.bounds.size.width, ch = (int)window.contentView.bounds.size.height;
	uint8_t *px = calloc((size_t)w * h, 4);
	CGColorSpaceRef space = CGImageGetColorSpace(image);
	CGColorSpaceRef rgb = CGColorSpaceCreateDeviceRGB();
	CGContextRef c = CGBitmapContextCreate(px, w, h, 8, (size_t)w * 4,
	                                       space && CGColorSpaceGetModel(space) == kCGColorSpaceModelRGB ? space : rgb,
	                                       kCGImageAlphaPremultipliedLast);
	CGContextDrawImage(c, CGRectMake(0, 0, w, h), image);
	// The content is the picture's last ch rows; green is the triangle's, and nothing else's in it.
	int x0 = cw, x1 = 0, y0 = ch, y1 = 0;
	for (int y = 0; y < ch && y < h; y++)
		for (int x = 0; x < cw && x < w; x++) {
			const uint8_t *p = px + 4 * ((size_t)(h - ch + y > 0 ? h - ch + y : 0) * w + x);
			if (p[1] < 180 || p[2] > 120) continue;
			x0 = MIN(x0, x), x1 = MAX(x1, x + 1), y0 = MIN(y0, y), y1 = MAX(y1, y + 1);
		}
	const int slack = 4;
	BOOL ok = abs(x0 - cw / 4) <= slack && abs(x1 - cw * 3 / 4) <= slack && abs(y0 - ch / 4) <= slack &&
	          abs(y1 - ch * 3 / 4) <= slack;
	const uint8_t *m = px + 4 * ((size_t)(h - ch / 2) * w + cw / 2);
	printf("the window's picture %dx%d, content %dx%d: middle (%u, %u, %u), green x %d-%d, y %d-%d\nshown: %s\n", w, h,
	       cw, ch, m[0], m[1], m[2], x0, x1, y0, y1, ok ? "pass" : "FAIL");
	CGContextRelease(c);
	CGColorSpaceRelease(rgb);
	CGImageRelease(image);
	free(px);
}

@interface GLWDelegate : NSObject <NSApplicationDelegate>
@property(strong) NSWindow *window;
@property(strong) GLWView *view;
@end

@implementation GLWDelegate
- (void)applicationDidFinishLaunching:(NSNotification *)n {
	NSOpenGLPixelFormatAttribute attrs[] = {NSOpenGLPFAAccelerated, NSOpenGLPFADoubleBuffer, NSOpenGLPFAColorSize, 24,
	                                        NSOpenGLPFAAlphaSize, 8, NSOpenGLPFAOpenGLProfile,
	                                        gCore ? NSOpenGLProfileVersion3_2Core : NSOpenGLProfileVersionLegacy, 0};
	NSOpenGLPixelFormat *pf = [[NSOpenGLPixelFormat alloc] initWithAttributes:attrs];
	if (!pf) {
		printf("no accelerated pixel format\n");
		exit(1);
	}
	GLint renderer = 0;
	[pf getValues:&renderer forAttribute:NSOpenGLPFARendererID forVirtualScreen:0];
	printf("pixel format: renderer 0x%08x, layer-backed %d, core %d\n", renderer, gLayer, gCore);
	self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(100, 100, 256, 256)
	                                          styleMask:NSWindowStyleMaskTitled
	                                            backing:NSBackingStoreBuffered
	                                              defer:NO];
	self.window.title = @"gl_window";
	self.view = [[GLWView alloc] initWithFrame:NSMakeRect(0, 0, 256, 256) pixelFormat:pf];
	self.view.wantsBestResolutionOpenGLSurface = gLayer;
	self.view.wantsLayer = gLayer;
	self.window.contentView = self.view;
	[self.window makeKeyAndOrderFront:nil];
	[NSApp activateIgnoringOtherApps:YES];
	uint64_t t0 = mach_absolute_time();
	__block int frame = 0;
	[NSTimer scheduledTimerWithTimeInterval:0
	                                repeats:YES
	                                  block:^(NSTimer *t) {
		                                  if (gResize && frame == gFrames / 2) {
			                                  [self.window setContentSize:NSMakeSize(320, 200)];
			                                  printf("frame %d: resized to 320x200\n", frame);
		                                  }
		                                  self.view.frameIndex = frame;
		                                  [self.view display];
		                                  if (++frame == gFrames) {
			                                  [t invalidate];
			                                  mach_timebase_info_data_t tb;
			                                  mach_timebase_info(&tb);
			                                  double ms = (double)(mach_absolute_time() - t0) * tb.numer / tb.denom / 1e6;
			                                  printf("%d frames, %.2f ms each\n", gFrames, ms / gFrames);
			                                  if (gShown)
				                                  dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC),
				                                                 dispatch_get_main_queue(), ^{
					                                                 shown(self.window);
				                                                 });
			                                  dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(gHold * 1e9)),
			                                                 dispatch_get_main_queue(), ^{
				                                                 exit(0);
			                                                 });
		                                  }
	                                  }];
}
@end

int main(int argc, char **argv) {
	@autoreleasepool {
		setvbuf(stdout, NULL, _IOLBF, 0);
		int c;
		while ((c = getopt(argc, argv, "lcrwb:n:t:")) != -1) {
			if (c == 'l') gLayer = YES;
			else if (c == 'c') gCore = YES;
			else if (c == 'r') gResize = YES;
			else if (c == 'w') gShown = YES;
			else if (c == 'b') {
				if (sscanf(optarg, "%dx%d", &gBacking[0], &gBacking[1]) != 2 || gBacking[0] < 1 || gBacking[1] < 1)
					return 2;
			} else if (c == 'n') gFrames = atoi(optarg);
			else if (c == 't') gHold = atof(optarg);
			else return 2;
		}
		NSApplication *app = [NSApplication sharedApplication];
		[app setActivationPolicy:NSApplicationActivationPolicyRegular];
		GLWDelegate *d = [GLWDelegate new];
		app.delegate = d;
		[app run];
	}
	return 0;
}
