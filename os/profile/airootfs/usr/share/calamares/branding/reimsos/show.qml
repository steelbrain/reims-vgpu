/* The installer's slideshow while it installs: one page of plain text. */
import QtQuick 2.15
import calamares.slideshow 1.0

Presentation {
    id: presentation

    Slide {
        anchors.fill: parent

        Rectangle {
            anchors.fill: parent
            color: "#1F2933"
        }

        Text {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.margins: 40
            color: "#FFFFFF"
            font.pixelSize: 18
            wrapMode: Text.WordWrap
            horizontalAlignment: Text.AlignLeft
            text: "Installing Reims OS.\n\nThe installer downloads CachyOS's packages for the system and the desktop you chose, so the computer needs its network until the install ends. reims-ctl, the QEMU it runs and Reims OS's settings come from this ISO."
        }
    }
}
