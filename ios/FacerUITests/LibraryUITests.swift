import XCTest

final class LibraryUITests: XCTestCase {
    func testTrackerSelection() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launch()
        let menu = app.buttons["Tracking mode"]
        XCTAssertTrue(menu.waitForExistence(timeout: 8))
        let initial = try XCTUnwrap(menu.value as? String)
        XCTAssertTrue(["GPT", "Claude"].contains(initial))
        for choice in [initial == "GPT" ? "Claude" : "GPT", initial] {
            menu.tap()
            let item = app.buttons[choice].firstMatch
            XCTAssertTrue(item.waitForExistence(timeout: 4))
            item.tap()
            let match = NSPredicate(format: "value == %@", choice)
            XCTAssertTrue(app.buttons.matching(match).firstMatch.waitForExistence(timeout: 4))
            XCTAssertEqual(menu.value as? String, choice)
        }
        #endif
    }

    func testSelectionAndConfirmation() throws {
        #if targetEnvironment(simulator)
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchArguments = ["-sampleLibrary", "-scanList", "NO", "-scanSort", "Newest first"]
        app.launch()
        let library = app.buttons["Scans"]
        XCTAssertTrue(library.waitForExistence(timeout: 10))
        saveScreen("Camera")
        library.tap()
        XCTAssertTrue(app.buttons["Select"].waitForExistence(timeout: 10))
        saveScreen("Grid")
        app.buttons["Scan Settings"].tap()
        app.buttons["List"].tap()
        XCTAssertTrue(app.staticTexts["20261206-130000"].waitForExistence(timeout: 4) || app.buttons.matching(NSPredicate(format: "label CONTAINS '20261206'")).count > 0)
        saveScreen("List")
        app.buttons["Select"].tap()
        app.buttons["Select All"].tap()
        XCTAssertTrue(app.buttons["Export ZIP"].isEnabled)
        saveScreen("Selection")
        app.buttons["Delete copies"].tap()
        app.buttons["Delete from iPhone (6)"].tap()
        XCTAssertTrue(app.buttons["Delete 6 Scans"].waitForExistence(timeout: 5))
        saveScreen("Confirm")
        app.buttons["Cancel"].firstMatch.tap()
        #else
        throw XCTSkip("Synthetic library uses the simulator only.")
        #endif
    }

    func testFavoriteAndBulkShare() throws {
        #if targetEnvironment(simulator)
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchArguments = ["-sampleLibrary", "-scanList", "YES"]
        app.launch()
        XCTAssertTrue(app.buttons["Scans"].waitForExistence(timeout: 10))
        app.buttons["Scans"].tap()
        let menu = app.buttons["Scan actions"].firstMatch
        XCTAssertTrue(menu.waitForExistence(timeout: 10))
        menu.tap()
        if app.buttons["Remove Favorite"].exists {
            app.buttons["Remove Favorite"].tap()
            menu.tap()
        }
        app.buttons["Favorite"].tap()
        menu.tap()
        XCTAssertTrue(app.buttons["Remove Favorite"].waitForExistence(timeout: 4))
        app.buttons["Remove Favorite"].tap()
        app.buttons["Select"].tap()
        app.buttons["Select All"].tap()
        app.buttons["Export ZIP"].tap()
        XCTAssertTrue(app.otherElements["ActivityListView"].waitForExistence(timeout: 5) ||
                      app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'Facer Scans'")).count > 0 ||
                      app.buttons["Save to Files"].exists)
        saveScreen("Share")
        #else
        throw XCTSkip("Synthetic library uses the simulator only.")
        #endif
    }

    private func saveScreen(_ name: String) {
        let shot = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        shot.name = name
        shot.lifetime = .keepAlways
        add(shot)
    }
}
